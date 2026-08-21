import React, { useState, useMemo } from "react";
import {
  FileText,
  Copy,
  Check,
  Download,
  BookOpen,
  Cpu,
  Layers,
  BarChart3,
  AlertTriangle,
  MessageSquare,
  Sparkles,
  ExternalLink,
  Calculator,
  Code2,
  Terminal
} from "lucide-react";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { AuditorChat } from "./AuditorChat";
import { FLOPsCalculator } from "./FLOPsCalculator";
import { ImplementationBlueprint } from "./ImplementationBlueprint";

interface ReportViewProps {
  report: string;
  paperTitle: string;
  arxivId?: string;
  onReset: () => void;
}

export const ReportView: React.FC<ReportViewProps> = ({ report, paperTitle, arxivId, onReset }) => {
  const [activeTab, setActiveTab] = useState<"report" | "code" | "calculator" | "qa">("report");
  const [copiedReport, setCopiedReport] = useState(false);

  const handleCopyReport = () => {
    navigator.clipboard.writeText(report);
    setCopiedReport(true);
    setTimeout(() => setCopiedReport(false), 2000);
  };

  const handleDownloadReport = () => {
    const blob = new Blob([report], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `Audit-${(paperTitle || "Paper").replace(/[^a-zA-Z0-9]/g, "-")}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      {/* Top Paper Header Card */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 sm:p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                <Sparkles className="w-3.5 h-3.5 text-emerald-600" />
                Engineering Audit Verified
              </span>
              {arxivId && (
                <a
                  href={`https://arxiv.org/abs/${arxivId}`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200 transition-colors"
                >
                  <span className="font-mono">arXiv:{arxivId}</span>
                  <ExternalLink className="w-3 h-3 text-slate-400" />
                </a>
              )}
            </div>
            <h1 className="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight">
              {paperTitle || "Research Architecture & Systems Analysis"}
            </h1>
            <p className="text-xs sm:text-sm text-slate-500">
              LaTeX mathematical derivations • Verified benchmark matrices • Memory bandwidth & hardware profiling
            </p>
          </div>

          {/* Action Buttons */}
          <div className="flex items-center gap-2 flex-wrap">
            <button
              onClick={handleCopyReport}
              className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium border border-slate-200 transition-colors"
              title="Copy markdown text"
            >
              {copiedReport ? (
                <>
                  <Check className="w-4 h-4 text-emerald-600" />
                  <span className="text-emerald-700 font-semibold">Copied!</span>
                </>
              ) : (
                <>
                  <Copy className="w-4 h-4 text-slate-500" />
                  <span>Copy (.md)</span>
                </>
              )}
            </button>

            <button
              onClick={handleDownloadReport}
              className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium border border-slate-200 transition-colors"
              title="Download as Markdown"
            >
              <Download className="w-4 h-4 text-slate-500" />
              <span>Download</span>
            </button>
          </div>
        </div>

        {/* View Mode Tabs */}
        <div className="flex items-center gap-2 mt-5 pt-4 border-t border-slate-100 flex-wrap">
          <button
            onClick={() => setActiveTab("report")}
            className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              activeTab === "report"
                ? "bg-indigo-600 text-white shadow-xs"
                : "bg-slate-100 text-slate-600 hover:bg-slate-200 hover:text-slate-900"
            }`}
          >
            <FileText className="w-4 h-4" />
            <span>Technical Audit & Math</span>
          </button>

          <button
            onClick={() => setActiveTab("code")}
            className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              activeTab === "code"
                ? "bg-indigo-600 text-white shadow-xs"
                : "bg-slate-100 text-slate-600 hover:bg-slate-200 hover:text-slate-900"
            }`}
          >
            <Code2 className="w-4 h-4" />
            <span>PyTorch / Triton Blueprint</span>
          </button>

          <button
            onClick={() => setActiveTab("calculator")}
            className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              activeTab === "calculator"
                ? "bg-indigo-600 text-white shadow-xs"
                : "bg-slate-100 text-slate-600 hover:bg-slate-200 hover:text-slate-900"
            }`}
          >
            <Calculator className="w-4 h-4" />
            <span>GPU Roofline & Sizing</span>
          </button>

          <button
            onClick={() => setActiveTab("qa")}
            className={`flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-all ${
              activeTab === "qa"
                ? "bg-indigo-600 text-white shadow-xs"
                : "bg-slate-100 text-slate-600 hover:bg-slate-200 hover:text-slate-900"
            }`}
          >
            <Terminal className="w-4 h-4" />
            <span>Systems Q&A Terminal</span>
          </button>
        </div>
      </div>

      {/* Main Content Area */}
      {activeTab === "report" && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 sm:p-8">
          <div className="max-w-4xl mx-auto">
            <MarkdownRenderer content={report} />
          </div>
        </div>
      )}

      {activeTab === "code" && (
        <ImplementationBlueprint paperTitle={paperTitle} arxivId={arxivId} report={report} />
      )}

      {activeTab === "calculator" && (
        <FLOPsCalculator />
      )}

      {activeTab === "qa" && (
        <AuditorChat report={report} paperTitle={paperTitle} />
      )}
    </div>
  );
};

