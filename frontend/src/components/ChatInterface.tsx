import { useState, useRef, useEffect } from "react";
import type { FormEvent } from "react";
import type { ChatMessage } from "../services/chatService";

interface ChatInterfaceProps {
  messages: ChatMessage[];
  ourRAGMessages?: ChatMessage[];
  arch1Messages?: ChatMessage[];
  arch2Messages?: ChatMessage[];
  arch3Messages?: ChatMessage[];
  isLoading: boolean;
  onSendMessage: (message: string) => void;
  messagesEndRef: React.RefObject<HTMLDivElement | null>;
}

// Per-model visual identity. Full class strings are used (no string
// interpolation) so Tailwind's JIT compiler keeps them in the build.
interface PanelTheme {
  key: string;
  name: string;
  subtitle: string;
  icon: string;
  header: string; // gradient for the panel header
  chip: string; // small badge next to the name
  dot: string; // "online" indicator color
  assistantAccent: string; // left border accent on assistant bubbles
  label: string; // assistant sender label color
}

const PANELS: PanelTheme[] = [
  {
    key: "our",
    name: "Our RAG",
    subtitle: "Memory-aware · RL retrieval",
    icon: "🧠",
    header: "from-sky-600 to-blue-700",
    chip: "bg-sky-100 text-sky-700",
    dot: "bg-sky-400",
    assistantAccent: "border-l-sky-400",
    label: "text-sky-600",
  },
  {
    key: "hybrid",
    name: "Hybrid RAG",
    subtitle: "Dense + lexical fusion",
    icon: "🔀",
    header: "from-emerald-600 to-teal-700",
    chip: "bg-emerald-100 text-emerald-700",
    dot: "bg-emerald-400",
    assistantAccent: "border-l-emerald-400",
    label: "text-emerald-600",
  },
  {
    key: "fid",
    name: "FID RAG",
    subtitle: "Fusion-in-decoder",
    icon: "🔗",
    header: "from-violet-600 to-purple-700",
    chip: "bg-violet-100 text-violet-700",
    dot: "bg-violet-400",
    assistantAccent: "border-l-violet-400",
    label: "text-violet-600",
  },
  {
    key: "agentic",
    name: "Agentic RAG",
    subtitle: "Tool-using agent",
    icon: "🤖",
    header: "from-amber-500 to-orange-600",
    chip: "bg-amber-100 text-amber-700",
    dot: "bg-amber-400",
    assistantAccent: "border-l-amber-400",
    label: "text-amber-600",
  },
];

function ChatInterface({
  messages,
  ourRAGMessages,
  arch1Messages,
  arch2Messages,
  arch3Messages,
  isLoading,
  onSendMessage,
  messagesEndRef,
}: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const panel2EndRef = useRef<HTMLDivElement | null>(null);
  const panel3EndRef = useRef<HTMLDivElement | null>(null);
  const panel4EndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    // Auto-scroll each panel to the latest message when something changes.
    panel2EndRef.current?.scrollIntoView({ behavior: "smooth" });
    panel3EndRef.current?.scrollIntoView({ behavior: "smooth" });
    panel4EndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, ourRAGMessages, arch1Messages, arch2Messages, arch3Messages]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (input.trim() && !isLoading) {
      onSendMessage(input);
      setInput("");
    }
  };

  const handleCopy = async (id: string, content: string) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(null), 1500);
    } catch {
      /* Clipboard may be unavailable; fail silently. */
    }
  };

  const formatTime = (date: Date) =>
    new Date(date).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });

  // Interleave user and assistant messages into a single ordered stream.
  const combineMessages = (
    userMessages: ChatMessage[],
    assistantMessages: ChatMessage[]
  ): ChatMessage[] => {
    const combined: ChatMessage[] = [];
    const maxLength = Math.max(userMessages.length, assistantMessages.length);
    for (let i = 0; i < maxLength; i++) {
      if (i < userMessages.length) combined.push(userMessages[i]);
      if (i < assistantMessages.length) combined.push(assistantMessages[i]);
    }
    return combined;
  };

  const renderMessages = (
    theme: PanelTheme,
    messagesToShow: ChatMessage[],
    endRef?: React.RefObject<HTMLDivElement | null>
  ) => {
    if (messagesToShow.length === 0 && !isLoading) {
      return (
        <div className="flex flex-col items-center justify-center h-full text-center p-6">
          <div className="text-4xl mb-3 grayscale opacity-70">{theme.icon}</div>
          <h3 className="text-base font-semibold text-gray-700 mb-1">
            {theme.name}
          </h3>
          <p className="text-xs text-gray-400 max-w-[14rem]">
            {theme.subtitle}. Ask a question below to compare this model's
            answer.
          </p>
        </div>
      );
    }

    return (
      <>
        {messagesToShow.map((message) => {
          const isUser = message.role === "user";
          return (
            <div
              key={`${message.id}-${theme.key}`}
              className={`group flex mb-4 animate-[fadeIn_0.3s_ease-in] ${
                isUser ? "justify-end" : "justify-start"
              }`}
            >
              <div
                className={`relative max-w-[88%] px-4 py-3 rounded-2xl shadow-sm ${
                  isUser
                    ? "bg-gradient-to-br from-slate-800 via-blue-800 to-sky-600 text-white rounded-br-md"
                    : `bg-white text-gray-700 border border-gray-200 border-l-[3px] ${theme.assistantAccent} rounded-bl-md`
                }`}
              >
                <div className="flex justify-between items-center mb-1.5 text-[11px]">
                  <span
                    className={`font-semibold uppercase tracking-wide ${
                      isUser ? "text-white/80" : theme.label
                    }`}
                  >
                    {isUser ? "You" : theme.name}
                  </span>
                  <span
                    className={`ml-3 ${
                      isUser ? "text-white/60" : "text-gray-400"
                    }`}
                  >
                    {formatTime(message.timestamp)}
                  </span>
                </div>
                <div className="leading-relaxed break-words whitespace-pre-wrap text-sm">
                  {message.content}
                </div>

                {!isUser && message.content && (
                  <button
                    type="button"
                    onClick={() => handleCopy(`${message.id}-${theme.key}`, message.content)}
                    className="absolute -top-2 -right-2 opacity-0 group-hover:opacity-100 focus:opacity-100 transition-opacity bg-white border border-gray-200 text-gray-500 hover:text-gray-800 rounded-md px-1.5 py-0.5 text-[10px] font-medium shadow-sm"
                    aria-label="Copy answer"
                  >
                    {copiedId === `${message.id}-${theme.key}` ? "Copied" : "Copy"}
                  </button>
                )}
              </div>
            </div>
          );
        })}

        {isLoading && (
          <div className="flex mb-4 justify-start animate-[fadeIn_0.3s_ease-in]">
            <div
              className={`max-w-[88%] px-4 py-3 rounded-2xl shadow-sm bg-white text-gray-700 border border-gray-200 border-l-[3px] ${theme.assistantAccent} rounded-bl-md`}
            >
              <div className="flex justify-between items-center mb-1.5 text-[11px]">
                <span className={`font-semibold uppercase tracking-wide ${theme.label}`}>
                  {theme.name}
                </span>
              </div>
              <div className="flex gap-1.5 py-1.5">
                <span className="w-2 h-2 rounded-full bg-gray-400 animate-[typing_1.4s_infinite_ease-in-out]"></span>
                <span className="w-2 h-2 rounded-full bg-gray-400 animate-[typing_1.4s_infinite_ease-in-out] [animation-delay:0.2s]"></span>
                <span className="w-2 h-2 rounded-full bg-gray-400 animate-[typing_1.4s_infinite_ease-in-out] [animation-delay:0.4s]"></span>
              </div>
            </div>
          </div>
        )}
        {endRef && <div ref={endRef} />}
      </>
    );
  };

  const panelMessages = [
    combineMessages(messages, ourRAGMessages || []),
    combineMessages(messages, arch1Messages || []),
    combineMessages(messages, arch2Messages || []),
    combineMessages(messages, arch3Messages || []),
  ];
  const panelEndRefs = [messagesEndRef, panel2EndRef, panel3EndRef, panel4EndRef];

  return (
    <div className="flex flex-col h-full">
      {/* Four Equal Panels Grid */}
      <div className="flex-1 grid grid-cols-2 grid-rows-2 gap-px bg-gray-200 overflow-hidden">
        {PANELS.map((theme, i) => (
          <div key={theme.key} className="bg-white overflow-hidden flex flex-col">
            <div
              className={`sticky top-0 z-10 shrink-0 bg-gradient-to-r ${theme.header} text-white px-4 py-3 shadow-sm flex items-center justify-between`}
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <span className="text-lg leading-none">{theme.icon}</span>
                <div className="min-w-0">
                  <div className="font-bold text-sm leading-tight truncate">
                    {theme.name}
                  </div>
                  <div className="text-[11px] text-white/70 leading-tight truncate">
                    {theme.subtitle}
                  </div>
                </div>
              </div>
              <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide bg-white/15 rounded-full px-2 py-0.5 ring-1 ring-white/20">
                <span className={`h-1.5 w-1.5 rounded-full ${theme.dot} ${isLoading ? "animate-pulse" : ""}`} />
                {isLoading ? "Thinking" : "Ready"}
              </span>
            </div>
            <div className="flex-1 overflow-y-auto p-4 bg-gradient-to-b from-gray-50 to-white scrollbar-slim">
              {renderMessages(theme, panelMessages[i], panelEndRefs[i])}
            </div>
          </div>
        ))}
      </div>

      {/* Single Sticky Input Form */}
      <form
        className="sticky bottom-0 p-4 md:p-5 bg-white border-t border-gray-200 shadow-[0_-4px_16px_-8px_rgba(0,0,0,0.15)] shrink-0"
        onSubmit={handleSubmit}
      >
        <div className="flex gap-3 items-center max-w-full">
          <div className="relative flex-1">
            <input
              type="text"
              className="w-full pl-11 pr-4 py-3.5 bg-gray-50 border-2 border-gray-200 rounded-xl text-base transition-all focus:outline-none focus:border-sky-500 focus:bg-white focus:ring-4 focus:ring-sky-500/10 disabled:bg-gray-100 disabled:cursor-not-allowed"
              placeholder="Ask all four RAG models a question…"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isLoading}
              aria-label="Message"
            />
            <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-gray-400">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
              </svg>
            </span>
          </div>
          <button
            type="submit"
            className="px-5 py-3.5 bg-gradient-to-r from-slate-900 via-blue-800 to-sky-500 text-white rounded-xl flex items-center justify-center gap-2 font-semibold transition-all min-w-[56px] hover:-translate-y-0.5 hover:shadow-lg hover:shadow-sky-500/30 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:translate-y-0 disabled:hover:shadow-none"
            disabled={!input.trim() || isLoading}
          >
            {isLoading ? (
              <svg className="animate-spin" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
                <path d="M21 12a9 9 0 1 1-6.219-8.56" />
              </svg>
            ) : (
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="22" y1="2" x2="11" y2="13"></line>
                <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
              </svg>
            )}
          </button>
        </div>
        <p className="mt-2 text-[11px] text-gray-400 text-center">
          Press <kbd className="px-1 py-0.5 rounded bg-gray-100 border border-gray-200 font-sans">Enter</kbd> to send to all models at once
        </p>
      </form>
    </div>
  );
}

export default ChatInterface;
