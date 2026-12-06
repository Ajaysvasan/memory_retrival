import { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import {
  chatService,
  type ChatMessage,
  type ChatMetrics,
} from "../services/chatService";
import ChatInterface from "./ChatInterface";
import MetricsPanel from "./MetricsPanel";

function Chat() {
  const navigate = useNavigate();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  const [ourRAGMessage, setourRAGMessage] = useState<ChatMessage[]>([]);
  const [arch1Message, setArch1Message] = useState<ChatMessage[]>([]);
  const [arch2Message, setArch2Message] = useState<ChatMessage[]>([]);
  const [arch3Message, setArch3Message] = useState<ChatMessage[]>([]);
  const [currentMetrics, setCurrentMetrics] = useState<ChatMetrics | null>(
    null
  );
  const [averageMetrics, setAverageMetrics] = useState<ChatMetrics>({
    confidenceScore: 0,
    latency: 0,
    accuracy: 0,
  });
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    // Scroll to bottom when new message arrives
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Number of queries sent so far (user messages are the single source of truth).
  const queryCount = messages.filter((m) => m.role === "user").length;

  useEffect(() => {
    // Maintain a running average of metrics across all queries.
    // Keyed only on `currentMetrics` (a fresh object per response) so it runs
    // exactly once per answer instead of re-counting on every message change.
    if (!currentMetrics) return;
    const n = queryCount;
    setAverageMetrics((prev) => {
      if (n <= 1) return currentMetrics;
      return {
        confidenceScore:
          (prev.confidenceScore * (n - 1) + currentMetrics.confidenceScore) / n,
        latency: (prev.latency * (n - 1) + currentMetrics.latency) / n,
        accuracy: (prev.accuracy * (n - 1) + currentMetrics.accuracy) / n,
      };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentMetrics]);

  const handleSendMessage = async (content: string) => {
    if (!content.trim() || isLoading) return;

    // Add user message
    const userMessage: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      content: content.trim(),
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsLoading(true);

    try {
      const response = await chatService.sendMessage(content.trim());
      console.warn(response);

      // Add assistant message for Our RAG
      const ourRAG: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: response.model_one_answer,
        timestamp: new Date(),
      };

      // Add assistant message for Arch1
      const arch1: ChatMessage = {
        id: (Date.now() + 2).toString(),
        role: "assistant",
        content: response.model_two_answer,
        timestamp: new Date(),
      };

      // Add assistant message for Arch2
      const arch2: ChatMessage = {
        id: (Date.now() + 3).toString(),
        role: "assistant",
        content: response.model_three_answer,
        timestamp: new Date(),
      };

      // Add assistant message for Arch3
      const arch3: ChatMessage = {
        id: (Date.now() + 4).toString(),
        role: "assistant",
        content: response.model_four_answer,
        timestamp: new Date(),
      };

      setourRAGMessage((prev) => [...prev, ourRAG]);
      setArch1Message((prev) => [...prev, arch1]);
      setArch2Message((prev) => [...prev, arch2]);
      setArch3Message((prev) => [...prev, arch3]);

      // Surface the metrics for this query so the Performance panel updates.
      setCurrentMetrics(response.metrics);
    } catch (error: any) {
      // Add error message to all panels
      const errorMessage: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: `Error: ${error.message || "Failed to get response"}`,
        timestamp: new Date(),
      };

      setourRAGMessage((prev) => [...prev, errorMessage]);
      setArch1Message((prev) => [...prev, errorMessage]);
      setArch2Message((prev) => [...prev, errorMessage]);
      setArch3Message((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleClearChat = () => {
    setMessages([]);
    setourRAGMessage([]);
    setArch1Message([]);
    setArch2Message([]);
    setArch3Message([]);
    setCurrentMetrics(null);
    setAverageMetrics({
      confidenceScore: 0,
      latency: 0,
      accuracy: 0,
    });
  };

  return (
    <div className="h-screen flex flex-col bg-slate-50 overflow-hidden">
      <header className="bg-gradient-to-r from-slate-900 via-blue-800 to-sky-500 text-white py-4 shadow-md shrink-0">
        <div className="max-w-full mx-auto px-4 lg:px-8 flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4 lg:gap-0">
          <div className="flex items-center gap-3">
            <span className="grid h-10 w-10 place-items-center rounded-xl bg-white/15 text-xl shadow-inner ring-1 ring-white/20">
              🧠
            </span>
            <div className="flex flex-col gap-0.5">
              <h1 className="text-xl lg:text-2xl font-bold leading-tight">
                Memory-Aware RAG
              </h1>
              <p className="text-xs lg:text-sm text-white/70 leading-tight">
                Comparing four retrieval architectures side by side
              </p>
            </div>
          </div>
          <div className="flex gap-2 lg:gap-3 items-center w-full lg:w-auto justify-end">
            <button
              className="px-3 lg:px-4 py-1.5 lg:py-2 bg-white/15 text-white border border-white/25 rounded-lg text-xs lg:text-sm font-medium transition-all hover:bg-white/30 hover:-translate-y-0.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-white/70"
              onClick={handleClearChat}
            >
              Clear Chat
            </button>
            <button
              className="px-3 lg:px-4 py-1.5 lg:py-2 bg-white/15 text-white border border-white/25 rounded-lg text-xs lg:text-sm font-medium transition-all hover:bg-white/30 hover:-translate-y-0.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-white/70"
              onClick={() => navigate("/")}
            >
              Home
            </button>
          </div>
        </div>
      </header>

      <div className="flex-1 flex flex-col lg:flex-row overflow-hidden">
        {/* Chat Area */}
        <div className="flex-1 flex flex-col bg-white lg:border-r border-gray-200 overflow-hidden">
          <ChatInterface
            messages={messages}
            ourRAGMessages={ourRAGMessage}
            arch1Messages={arch1Message}
            arch2Messages={arch2Message}
            arch3Messages={arch3Message}
            isLoading={isLoading}
            onSendMessage={handleSendMessage}
            messagesEndRef={messagesEndRef}
          />
        </div>

        {/* Metrics Panel */}
        <div className="w-full lg:w-[400px] flex flex-col bg-white lg:border-l border-t lg:border-t-0 border-gray-200 overflow-hidden">
          <MetricsPanel
            currentMetrics={currentMetrics}
            averageMetrics={averageMetrics}
            totalMessages={queryCount}
          />
        </div>
      </div>
    </div>
  );
}

export default Chat;
