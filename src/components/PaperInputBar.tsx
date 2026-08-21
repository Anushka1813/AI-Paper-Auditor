import React, { useState, useRef } from "react";
import {
  UploadCloud,
  FileText,
  Sparkles,
  ArrowRight,
  X,
  Loader2,
  FileUp,
  ClipboardPaste,
  CheckCircle2,
} from "lucide-react";

interface PaperInputBarProps {
  onAudit: (payload: {
    paperText?: string;
    pdfBase64?: string;
    pdfFileName?: string;
    paperTitle?: string;
    arxivId?: string;
    focusArea?: string;
  }) => Promise<void>;
  isLoading: boolean;
}

export const PaperInputBar: React.FC<PaperInputBarProps> = ({ onAudit, isLoading }) => {
  const [activeTab, setActiveTab] = useState<"upload" | "paste">("upload");

  // PDF / Document Upload state
  const [pdfFile, setPdfFile] = useState<{ file: File; base64: string } | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Paste Text state
  const [paperTitle, setPaperTitle] = useState("");
  const [paperText, setPaperText] = useState("");

  // Handle file selection
  const handleFile = (file: File) => {
    if (!file) return;
    const validExtensions = [".pdf", ".txt", ".tex", ".md", ".docx"];
    const hasValidExt = validExtensions.some((ext) => file.name.toLowerCase().endsWith(ext));
    if (file.type !== "application/pdf" && !hasValidExt) {
      alert("Please upload a PDF, TXT, LaTeX, or Markdown research paper file.");
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      setPdfFile({
        file,
        base64: reader.result as string,
      });
      setPaperTitle(file.name.replace(/\.[^/.]+$/, ""));
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  // Submit Audit Request
  const handleSubmit = async () => {
    if (isLoading) return;

    if (activeTab === "upload") {
      if (!pdfFile) {
        alert("Please select or drop a PDF research paper first.");
        return;
      }
      await onAudit({
        pdfBase64: pdfFile.base64,
        pdfFileName: pdfFile.file.name,
        paperTitle: paperTitle || pdfFile.file.name,
      });
    } else if (activeTab === "paste") {
      if (!paperText.trim()) {
        alert("Please paste the research paper text, abstract, or methodology.");
        return;
      }
      await onAudit({
        paperText,
        paperTitle: paperTitle.trim() || "Uploaded Paper Text",
      });
    }
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 sm:p-6 space-y-4">
      {/* Header & Mode Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
        <div>
          <h2 className="text-base sm:text-lg font-bold text-slate-900 flex items-center gap-2">
            <UploadCloud className="w-5 h-5 text-indigo-600" />
            Upload Research Paper
          </h2>
          <p className="text-xs sm:text-sm text-slate-500 mt-0.5">
            Upload your PDF or paste paper text to extract mathematical formulas, architecture, and benchmark analysis.
          </p>
        </div>

        {/* Tab Toggle */}
        <div className="flex items-center bg-slate-100 p-1 rounded-lg gap-1 text-xs font-medium text-slate-600 self-start sm:self-auto">
          <button
            onClick={() => setActiveTab("upload")}
            className={`px-3.5 py-1.5 rounded-md transition-all flex items-center gap-1.5 ${
              activeTab === "upload"
                ? "bg-white text-indigo-600 shadow-xs font-semibold"
                : "hover:text-slate-900"
            }`}
          >
            <FileUp className="w-3.5 h-3.5" />
            <span>Upload Document</span>
          </button>
          <button
            onClick={() => setActiveTab("paste")}
            className={`px-3.5 py-1.5 rounded-md transition-all flex items-center gap-1.5 ${
              activeTab === "paste"
                ? "bg-white text-indigo-600 shadow-xs font-semibold"
                : "hover:text-slate-900"
            }`}
          >
            <ClipboardPaste className="w-3.5 h-3.5" />
            <span>Paste Text</span>
          </button>
        </div>
      </div>

      {/* Upload File Panel */}
      {activeTab === "upload" && (
        <div className="space-y-3">
          <input
            type="file"
            ref={fileInputRef}
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
            accept=".pdf,.txt,.tex,.md"
            className="hidden"
          />

          {!pdfFile ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={`py-10 px-6 border-2 border-dashed rounded-xl text-center cursor-pointer transition-all ${
                isDragging
                  ? "border-indigo-500 bg-indigo-50/70 scale-[0.99]"
                  : "border-slate-200 hover:border-indigo-400 bg-slate-50/60 hover:bg-indigo-50/20"
              }`}
            >
              <div className="w-12 h-12 rounded-full bg-indigo-50 text-indigo-600 flex items-center justify-center mx-auto mb-3">
                <UploadCloud className="w-6 h-6" />
              </div>
              <p className="text-sm font-semibold text-slate-800">
                Click to browse or drag and drop your research paper
              </p>
              <p className="text-xs text-slate-400 mt-1">
                Supports PDF, TXT, LaTeX (.tex), or Markdown (.md)
              </p>
            </div>
          ) : (
            <div className="p-4 bg-slate-50 border border-slate-200 rounded-xl space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3 truncate">
                  <div className="w-10 h-10 rounded-lg bg-indigo-100 text-indigo-700 flex items-center justify-center shrink-0">
                    <FileText className="w-5 h-5" />
                  </div>
                  <div className="truncate">
                    <p className="font-semibold text-sm text-slate-900 truncate">{pdfFile.file.name}</p>
                    <p className="text-slate-400 text-xs mt-0.5">
                      {(pdfFile.file.size / (1024 * 1024)).toFixed(2)} MB • Ready for technical extraction
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => setPdfFile(null)}
                  className="p-1.5 text-slate-400 hover:text-slate-700 rounded-lg hover:bg-slate-200 transition-colors"
                  title="Remove file"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Paper Title (Optional override)
                </label>
                <input
                  type="text"
                  value={paperTitle}
                  onChange={(e) => setPaperTitle(e.target.value)}
                  placeholder={pdfFile.file.name.replace(/\.[^/.]+$/, "")}
                  className="w-full px-3 py-1.5 text-xs bg-white border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500"
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Paste Text Panel */}
      {activeTab === "paste" && (
        <div className="space-y-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Paper Title (Optional)
            </label>
            <input
              type="text"
              value={paperTitle}
              onChange={(e) => setPaperTitle(e.target.value)}
              placeholder="e.g. Deep Residual Learning for Image Recognition"
              className="w-full px-3.5 py-2 text-xs sm:text-sm bg-white border border-slate-200 rounded-lg text-slate-900 placeholder-slate-400 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Paper Content / Abstract / Methods
            </label>
            <textarea
              value={paperText}
              onChange={(e) => setPaperText(e.target.value)}
              placeholder="Paste paper text, abstract, architecture specifications, formulas, or empirical results here..."
              rows={6}
              className="w-full p-3.5 text-xs bg-white border border-slate-200 rounded-lg text-slate-900 placeholder-slate-400 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 font-sans leading-relaxed"
            />
          </div>
        </div>
      )}

      {/* Action Footer */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2">
        <div className="text-xs text-slate-500 flex items-center gap-1.5">
          {activeTab === "upload" && pdfFile && (
            <span className="flex items-center gap-1 text-emerald-600 font-medium">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Document attached: {pdfFile.file.name}
            </span>
          )}
          {activeTab === "upload" && !pdfFile && (
            <span>Drop a paper to begin extraction</span>
          )}
          {activeTab === "paste" && (
            <span>{paperText.trim() ? `${paperText.trim().split(/\s+/).length} words ready` : "Paste paper text to extract"}</span>
          )}
        </div>

        <button
          onClick={handleSubmit}
          disabled={isLoading || (activeTab === "upload" && !pdfFile) || (activeTab === "paste" && !paperText.trim())}
          className="w-full sm:w-auto px-6 py-2.5 bg-indigo-600 hover:bg-indigo-700 text-white font-medium rounded-lg text-sm transition-colors shadow-xs flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
        >
          {isLoading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Analyzing Paper...</span>
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4" />
              <span>Analyze Paper</span>
              <ArrowRight className="w-4 h-4" />
            </>
          )}
        </button>
      </div>
    </div>
  );
};
