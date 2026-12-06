import pytest

from config import Config
from core.lifecycle.system_gate import SystemGate
from core.lifecycle.versioning import SystemVersion


@pytest.fixture
def tmp_config(tmp_path, monkeypatch):
    """Point every Config path at a temporary directory."""
    data = tmp_path / "data"
    monkeypatch.setattr(Config, "DATA_DIR", data)
    monkeypatch.setattr(Config, "DATASET_DIR", data / "datasets")
    monkeypatch.setattr(Config, "EMBEDDINGS_PATH", data / "embeddings.npy")
    monkeypatch.setattr(Config, "TOPICS_PATH", data / "topic_centroids.npy")
    monkeypatch.setattr(Config, "FAISS_DIR", data / "faiss_indexes")
    monkeypatch.setattr(Config, "RL_MODEL_PATH", data / "rl_agent.pt")
    data.mkdir()
    return Config


def _add_dataset(config, name="doc.txt", content="hello world"):
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DATASET_DIR / name
    path.write_text(content)
    return path


def _create_artifacts(config):
    config.EMBEDDINGS_PATH.write_bytes(b"x")
    config.TOPICS_PATH.write_bytes(b"x")
    config.FAISS_DIR.mkdir(parents=True, exist_ok=True)


class TestConfig:
    def test_get_dataset_files_filters_and_recurses(self, tmp_config):
        _add_dataset(tmp_config, "b.txt")
        _add_dataset(tmp_config, "skip.csv")
        (tmp_config.DATASET_DIR / "sub").mkdir()
        (tmp_config.DATASET_DIR / "sub" / "a.PDF").write_bytes(b"%PDF")
        names = [p.name for p in tmp_config.get_dataset_files()]
        assert sorted(names) == ["a.PDF", "b.txt"]

    def test_get_dataset_files_missing_dir(self, tmp_config):
        assert tmp_config.get_dataset_files() == []

    def test_validate_creates_dirs_and_requires_data(self, tmp_config):
        with pytest.raises(RuntimeError, match="No dataset files"):
            tmp_config.validate()
        assert tmp_config.DATASET_DIR.is_dir() and tmp_config.FAISS_DIR.is_dir()

    def test_validate_passes_with_data(self, tmp_config):
        _add_dataset(tmp_config)
        tmp_config.validate()

    @pytest.mark.parametrize(
        "attr,value",
        [("NUM_TOPICS", 1), ("CHUNK_OVERLAP", 512), ("TOP_K", 0)],
    )
    def test_validate_rejects_bad_settings(self, tmp_config, monkeypatch, attr, value):
        _add_dataset(tmp_config)
        monkeypatch.setattr(Config, attr, value)
        with pytest.raises(ValueError):
            tmp_config.validate()


class TestSystemVersion:
    def test_file_hash(self, tmp_path):
        f = tmp_path / "f.txt"
        f.write_bytes(b"abc")
        assert SystemVersion.compute_file_hash(f) == (
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

    def test_missing_file_hash(self, tmp_path):
        assert SystemVersion.compute_file_hash(tmp_path / "nope") == "NOT_FOUND"

    def test_create_current_without_model(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("data")
        v = SystemVersion.create_current([f])
        assert set(v.dataset_hashes) == {"a.txt"}
        assert v.model_hash == "NO_MODEL"

    def test_compatibility_ignores_model_and_timestamp(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("data")
        v1 = SystemVersion.create_current([f])
        model = tmp_path / "m.pt"
        model.write_bytes(b"model")
        v2 = SystemVersion.create_current([f], model)
        assert v1.is_compatible(v2)

    def test_incompatible_when_dataset_changes(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("data")
        v1 = SystemVersion.create_current([f])
        f.write_text("changed")
        assert not v1.is_compatible(SystemVersion.create_current([f]))

    def test_config_hash_tracks_config(self, monkeypatch):
        before = SystemVersion.compute_config_hash()
        monkeypatch.setattr(Config, "TOP_K", Config.TOP_K + 1)
        assert SystemVersion.compute_config_hash() != before


class TestSystemGate:
    def test_init_required_when_artifacts_missing(self, tmp_config):
        _add_dataset(tmp_config)
        assert SystemGate(tmp_config).check_initialization_required()

    def test_init_required_without_version_file(self, tmp_config):
        _add_dataset(tmp_config)
        _create_artifacts(tmp_config)
        assert SystemGate(tmp_config).check_initialization_required()

    def test_not_required_after_saving_version(self, tmp_config):
        _add_dataset(tmp_config)
        _create_artifacts(tmp_config)
        gate = SystemGate(tmp_config)
        gate.save_version()
        assert not gate.check_initialization_required()

    @pytest.mark.parametrize("change", ["modify", "add", "remove"])
    def test_required_when_dataset_changes(self, tmp_config, change):
        doc = _add_dataset(tmp_config)
        _create_artifacts(tmp_config)
        gate = SystemGate(tmp_config)
        gate.save_version()
        if change == "modify":
            doc.write_text("something else")
        elif change == "add":
            _add_dataset(tmp_config, "new.txt")
        else:
            _add_dataset(tmp_config, "other.txt")
            doc.unlink()
        assert gate.check_initialization_required()

    def test_corrupt_version_file_requires_init(self, tmp_config):
        _add_dataset(tmp_config)
        _create_artifacts(tmp_config)
        gate = SystemGate(tmp_config)
        gate.version_file.write_bytes(b"garbage")
        assert gate.check_initialization_required()

    def test_runtime_requirements(self, tmp_config):
        gate = SystemGate(tmp_config)
        with pytest.raises(RuntimeError, match="Dataset directory not found"):
            gate.validate_runtime_requirements()
        tmp_config.DATASET_DIR.mkdir()
        with pytest.raises(RuntimeError, match="No dataset files"):
            gate.validate_runtime_requirements()
        _add_dataset(tmp_config)
        gate.validate_runtime_requirements()
