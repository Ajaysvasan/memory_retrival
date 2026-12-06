import pytest

from wikipedia_scraper.cleaner import TextCleaner
from wikipedia_scraper.topic_assigner import TopicAssigner


@pytest.fixture
def cleaner():
    return TextCleaner(config=None)


class TestTextCleaner:
    def test_empty(self, cleaner):
        assert cleaner.clean("") == ""
        assert cleaner.clean(None) == ""

    def test_removes_citations(self, cleaner):
        text = "Fact one.[1] Fact two[citation needed]. Fact three.[23]"
        assert cleaner.clean(text) == "Fact one. Fact two. Fact three."

    def test_removes_wiki_markup(self, cleaner):
        text = "{{Infobox}}'''Bold''' and ''italic'' [[Target|label]] and [[Plain]]"
        assert cleaner.clean(text) == "Bold and italic label and Plain"

    def test_normalises_whitespace(self, cleaner):
        assert cleaner.clean("  a \t  b\n\n\n\nc  ") == "a b\n\nc"

    def test_adds_space_between_sentences(self, cleaner):
        assert cleaner.clean("One.Two!Three") == "One. Two! Three"

    def test_clean_section(self, cleaner):
        section = {"heading": " Intro[1] ", "text": "Body  text.[2]", "level": 2}
        assert cleaner.clean_section(section) == {
            "heading": "Intro",
            "text": "Body text.",
            "level": 2,
        }


class TestTopicAssigner:
    def test_assigns_primary_and_secondary_topics(self):
        data = {
            "title": "Diabetic heart disease",
            "topic_id": "diabetes",
            "sections": [{"heading": "Causes", "text": "Viral infection may play a role"}],
        }
        assigned = TopicAssigner(config=None).assign(data)
        assert assigned["primary_topic_id"] == "diabetes"
        assert set(assigned["secondary_topics"]) == {
            "cardiovascular",
            "infectious_disease",
        }
        assert "primary_topic_id" not in data  # input not mutated

    def test_no_secondary_topics(self):
        data = {"title": "Gardening", "topic_id": "cancer", "sections": []}
        assert TopicAssigner(None).assign(data)["secondary_topics"] == []
