import React, { useState, useRef, useEffect } from "react";
import { Send, Bot, User, Sparkles, RefreshCw, Loader2, MessageSquare } from "lucide-react";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { ChatMessage } from "../types";

interface AuditorChatProps {
  report: string;
  paperTitle: string;
}

export const AuditorChat: React.FC<AuditorChatProps> = ({ report, paperTitle }) => {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "init-1",
      answer: `Hello! I have audited **${paperTitle || "this research paper"}**. You can ask me to derive equations, explain architectural bottlenecks, compare baseline benchmarks, or explain how to implement it in PyTorch.`,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    },
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const suggestedQuestions = [
    "Derive the primary mathematical formulation and loss gradients",
    "Analyze KV cache footprint vs standard MHA & GQA",
    "Provide a production PyTorch module with explicit tensor shape annotations",
    "What are the GPU memory-bandwidth & kernel launch bottlenecks in vLLM?",
    "How can this architecture be quantized to INT4 / FP8 without perplexity degradation?",
  ];

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSend = async (questionText?: string) => {
    const q = (questionText || input).trim();
    if (!q || isLoading) return;

    const userMessage: ChatMessage = {
      id: `user-${Date.now()}`,
      question: q,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);

    try {
      const response = await fetch("/api/auditor-qa", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          report,
          question: q,
          conversationHistory: messages,
        }),
      });

      if (!response.ok) {
        throw new Error("Failed to get answer from Auditor");
      }

      const data = await response.json();
      const botMessage: ChatMessage = {
        id: `bot-${Date.now()}`,
        answer: data.answer || "No response received.",
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (err: any) {
      setMessages((prev) => [
        ...prev,
        {
          id: `bot-${Date.now()}`,
          answer: `*Error processing question:* ${err.message || "Failed to communicate with Auditor."}`,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col h-[600px] bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between px-4 sm:px-6 py-3.5 border-b border-slate-100 bg-slate-50/50">
        <div className="flex items-center gap-2.5">
          <div className="p-1.5 rounded-lg bg-indigo-50 border border-indigo-100 text-indigo-600">
            <MessageSquare className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              Auditor Assistant
              <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                Online
              </span>
            </h3>
            <p className="text-xs text-slate-500 truncate max-w-md">
              Context: {paperTitle || "Analyzed Paper"}
            </p>
          </div>
        </div>

        <button
          onClick={() =>
            setMessages([
              {
                id: "init-reset",
                answer: `Conversation reset. What technical question would you like to explore regarding **${paperTitle || "the paper"}**?`,
                timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
              },
            ])
          }
          title="Reset conversation"
          className="p-1.5 text-slate-400 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4">
        {messages.map((msg, idx) => (
          <div key={msg.id || idx} className="space-y-3">
            {msg.question && (
              <div className="flex items-start justify-end gap-2.5">
                <div className="max-w-[85%] rounded-2xl rounded-tr-xs bg-indigo-600 text-white px-4 py-2.5 text-xs sm:text-sm shadow-xs">
                  <p>{msg.question}</p>
                  <span className="block text-[10px] text-indigo-200 text-right mt-1">{msg.timestamp}</span>
                </div>
                <div className="w-7 h-7 rounded-full bg-indigo-100 flex items-center justify-center text-indigo-700 shrink-0 mt-0.5">
                  <User className="w-4 h-4" />
                </div>
              </div>
            )}

            {(msg.answer || (isLoading && idx === messages.length - 1)) && (
              <div className="flex items-start gap-2.5">
                <div className="w-7 h-7 rounded-full bg-indigo-50 border border-indigo-100 flex items-center justify-center text-indigo-600 shrink-0 mt-0.5">
                  <Bot className="w-4 h-4" />
                </div>
                <div className="max-w-[90%] rounded-2xl rounded-tl-xs bg-slate-50 border border-slate-200 p-4 text-xs sm:text-sm text-slate-800 shadow-xs">
                  {msg.answer ? (
                    <MarkdownRenderer content={msg.answer} />
                  ) : (
                    <div className="flex items-center gap-2 text-slate-500 py-1 text-xs">
                      <Loader2 className="w-4 h-4 animate-spin text-indigo-600" />
                      <span>Formulating authoritative technical response...</span>
                    </div>
                  )}
                  {msg.timestamp && (
                    <span className="block text-[10px] text-slate-400 mt-2 text-right">
                      {msg.timestamp}
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>
        ))}
        <div ref={messagesEndRef} />
      </div>

      {/* Suggested prompts carousel */}
      {messages.length <= 2 && (
        <div className="px-4 py-2 bg-slate-50 border-t border-slate-100 flex items-center gap-1.5 overflow-x-auto text-xs scrollbar-none">
          <Sparkles className="w-3.5 h-3.5 text-amber-500 shrink-0 mr-1" />
          {suggestedQuestions.map((sq, i) => (
            <button
              key={i}
              onClick={() => handleSend(sq)}
              disabled={isLoading}
              className="shrink-0 px-3 py-1 rounded-full bg-white hover:bg-slate-100 text-slate-700 text-xs border border-slate-200 transition-colors"
            >
              {sq}
            </button>
          ))}
        </div>
      )}

      {/* Input bar */}
      <div className="p-3 sm:p-4 border-t border-slate-100 bg-white">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="flex items-center gap-2"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a technical question about equations, architectures, FLOPs, or code..."
            disabled={isLoading}
            className="flex-1 px-3.5 py-2 rounded-lg bg-white border border-slate-200 text-slate-900 placeholder-slate-400 text-xs sm:text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="p-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 text-white transition-colors cursor-pointer"
          >
            {isLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          </button>
        </form>
      </div>
    </div>
  );
};
