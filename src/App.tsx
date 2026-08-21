import React, { useState } from "react";
import {
  Sparkles,
  RefreshCw,
  AlertCircle,
  BookOpen,
  FileText,
  History
} from "lucide-react";
import { PaperInputBar } from "./components/PaperInputBar";
import { ReportView } from "./components/ReportView";

// Default comprehensive sample audit for immediate demonstration of the exact 5-section rubric
const DEFAULT_ATTENTION_AUDIT = `### 1. Abstract & Core Contribution
*   **The Problem:** Prior state-of-the-art sequence transduction models relied heavily on complex recurrent neural networks (e.g., LSTMs, GRUs) or gated convolutions with attention mechanisms. These recurrent architectures enforce sequential computation along token positions ($t=1, \\dots, T$), fundamentally prohibiting parallelization across training examples and sequence length, while suffering from gradient vanishing/exploding over long-range dependencies.
*   **The Novelty:** The paper introduces the **Transformer**, the first sequence transduction architecture dispensing entirely with recurrence and convolutions, relying solely on **Multi-Head Scaled Dot-Product Self-Attention** and sinusoidal positional encodings to compute global contextual representations in constant $O(1)$ sequential operations.

### 2. Architecture & Algorithmic Design
*   **Model Framework:** An autoregressive encoder-decoder architecture with 6 stacked identical encoder layers and 6 decoder layers. Each encoder layer consists of two sub-layers: (1) Multi-Head Self-Attention, and (2) a point-wise fully connected Feed-Forward Network (FFN) with ReLU activation ($d_{\\text{model}} = 512, d_{\\text{ff}} = 2048$). Residual connections surround each sub-layer followed by Layer Normalization: $\\text{LayerNorm}(x + \\text{Sublayer}(x))$. The decoder inserts a third sub-layer performing multi-head attention over the encoder output stack, accompanied by causal masking to prevent future token lookahead.
*   **Mathematical Formulations:**
    *   **Scaled Dot-Product Attention:**
        $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$
        where $Q, K \\in \\mathbb{R}^{n \\times d_k}$, $V \\in \\mathbb{R}^{n \\times d_v}$, and the scaling factor $\\frac{1}{\\sqrt{d_k}}$ prevents the dot products from growing excessively large for large dimensions (which would push softmax into regions with vanishing gradients).
    *   **Multi-Head Attention (MHA):**
        $$\\text{MultiHead}(Q, K, V) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h)W^O$$
        $$\\text{where } \\text{head}_i = \\text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$
        with parameter projection matrices $W_i^Q \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k}$, $W_i^K \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k}$, $W_i^V \\in \\mathbb{R}^{d_{\\text{model}} \\times d_v}$, and $W^O \\in \\mathbb{R}^{h d_v \\times d_{\\text{model}}}$.
    *   **Position-wise Feed-Forward Networks:**
        $$\\text{FFN}(x) = \\max(0, x W_1 + b_1) W_2 + b_2$$
    *   **Sinusoidal Positional Encoding:**
        $$PE_{(pos, 2i)} = \\sin\\left(\\frac{pos}{10000^{2i / d_{\\text{model}}}}\\right), \\quad PE_{(pos, 2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i / d_{\\text{model}}}}\\right)$$
*   **Implementation Details:**
    *   **Framework:** TensorFlow (Tensor2Tensor library).
    *   **Hardware:** Trained on a cluster of 8 NVIDIA P100 GPUs.
    *   **Hyperparameters:** Base model: $d_{\\text{model}}=512, d_{ff}=2048, h=8, P_{\\text{drop}}=0.1$, trained for $100,000$ steps ($12$ hours). Big model: $d_{\\text{model}}=1024, d_{ff}=4096, h=16, P_{\\text{drop}}=0.3$, trained for $300,000$ steps ($3.5$ days).
    *   **Optimizer:** Adam with $\\beta_1 = 0.9, \\beta_2 = 0.98, \\epsilon = 10^{-9}$, with learning rate schedule:
        $$lr = d_{\\text{model}}^{-0.5} \\cdot \\min\\left(\\text{step\\_num}^{-0.5}, \\text{step\\_num} \\cdot \\text{warmup\\_steps}^{-1.5}\\right)$$
        using $\\text{warmup\\_steps} = 4000$. Label smoothing $\\epsilon_{ls} = 0.1$.

### 3. Data Pipeline & Preprocessing
*   **Datasets:**
    *   **WMT 2014 English-to-German (EN-DE):** $4.5$ million sentence pairs (public benchmark).
    *   **WMT 2014 English-to-French (EN-FR):** $36$ million sentence pairs (public benchmark, split into 32k word-piece tokens).
*   **Preprocessing:**
    *   Sentences were tokenized using **Byte-Pair Encoding (BPE)** and **WordPiece** tokenization, resulting in a shared source-target vocabulary of approximately $37,000$ tokens for EN-DE and $32,000$ tokens for EN-FR.
    *   Sentence pairs were batched together by approximate sequence length, with each training batch containing approximately $25,000$ source tokens and $25,000$ target tokens.

### 4. Evaluation & Benchmarks
The following Markdown table compares the proposed Transformer against prior leading translation architectures on the WMT 2014 benchmarks:

| Model Architecture | EN-DE BLEU | EN-FR BLEU | Training Cost (FLOPs) | Hardware & Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **ByteNet** (Kalchbrenner et al., 2016) | 23.75 | — | $1.0 \\times 10^{19}$ | — |
| **Deep-Att + PosUnk** (Zhou et al., 2016) | — | 39.20 | $8.0 \\times 10^{20}$ | — |
| **GNMT + RL** (Wu et al., 2016) | 24.60 | 39.92 | $2.3 \\times 10^{19}$ | 8 K80 GPUs, 8.0 days |
| **ConvS2S** (Gehring et al., 2017) | 25.16 | 40.46 | $9.6 \\times 10^{18}$ | 8 P100 GPUs, 2.0 days |
| **MoE** (Shazeer et al., 2017) | 26.03 | 40.56 | $2.0 \\times 10^{19}$ | 32 K40 GPUs, 2.0 days |
| **Transformer (Base Model)** | **27.30** | **38.10** | **$3.3 \\times 10^{18}$** | 8 P100 GPUs, 12.0 hours |
| **Transformer (Big Model)** | **28.40** | **41.80** | **$2.3 \\times 10^{19}$** | 8 P100 GPUs, 3.5 days |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   **Quadratic Complexity with Sequence Length:** Full pairwise dot-product self-attention requires computing and materializing an $N \\times N$ attention matrix, yielding $O(N^2)$ memory and computational complexity, which creates acute GPU out-of-memory (OOM) bottlenecks for long-context sequences ($N > 4096$).
    *   **Autoregressive KV-Cache Memory Traffic:** During autoregressive inference decoding, previously computed Key and Value tensors must be cached across layers ($2 \\times \\text{layers} \\times \\text{heads} \\times d_k \\times N$). This creates severe GPU memory-bandwidth saturation ("memory wall"), where decoding latency is bounded by DRAM-to-SRAM transfer rather than compute throughput.
*   **Real-World Translation & Engineering Improvement:**
    *   **Adaptation Blueprint for Production LLMs:** Replace standard full multi-head attention with **Grouped-Query Attention (GQA)** or **Multi-Head Latent Attention (MLA)** coupled with **FlashAttention-3 / Flash-Decoding** fused kernel execution.
    *   *Implementation Impact:* For a $70\\text{B}$ parameter model with $8\\text{k}$ context window, GQA (e.g., 8 KV heads vs 64 Query heads) reduces KV-cache memory consumption by $8\\times$ ($87.5\\%$ reduction in VRAM per user session), allowing batch sizes during production deployment to scale from $b=4$ to $b=32$ on an 8x H100 node with zero degradation in empirical perplexity.`;

export default function App() {
  const [report, setReport] = useState<string>("");
  const [currentPaperTitle, setCurrentPaperTitle] = useState<string>("");
  const [currentArxivId, setCurrentArxivId] = useState<string | undefined>(undefined);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [loadingStep, setLoadingStep] = useState<string>("");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastPayload, setLastPayload] = useState<any>(null);
  const [auditHistory, setAuditHistory] = useState<Array<{ title: string; arxivId?: string; report: string; timestamp: string }>>([]);

  const handleAuditRequest = async (payload: {
    paperText?: string;
    pdfBase64?: string;
    pdfFileName?: string;
    paperTitle?: string;
    arxivId?: string;
    focusArea?: string;
  }) => {
    setIsLoading(true);
    setErrorMessage(null);
    setLastPayload(payload);
    setLoadingStep("Extracting architectural specifications & mathematical formulas...");

    const stepTimer1 = setTimeout(() => {
      setLoadingStep("Synthesizing empirical benchmark tables & baseline metrics...");
    }, 600);

    const stepTimer2 = setTimeout(() => {
      setLoadingStep("Formulating critical critique, systems overheads & translation to practice...");
    }, 1200);

    const paperName = payload.paperTitle || payload.pdfFileName || payload.arxivId || "Research Paper";
    setCurrentPaperTitle(paperName);
    setCurrentArxivId(payload.arxivId);

    try {
      const response = await fetch("/api/audit-paper", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, stream: true }),
      });

      const contentType = response.headers.get("content-type") || "";

      if (contentType.includes("text/event-stream") && response.body) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let accumulatedReport = "";
        let buffer = "";

        setReport("");

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n\n");
          buffer = lines.pop() || "";

          for (const block of lines) {
            const line = block.trim();
            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();
            if (!dataStr) continue;

            try {
              const parsed = JSON.parse(dataStr);
              if (parsed.error) {
                throw new Error(parsed.error);
              }
              if (parsed.chunk) {
                accumulatedReport += parsed.chunk;
                setReport(accumulatedReport);
                setLoadingStep("Streaming live audit report...");
              }
              if (parsed.done && parsed.fullText) {
                accumulatedReport = parsed.fullText;
                setReport(accumulatedReport);
              }
            } catch (jsonErr: any) {
              if (jsonErr.message && !jsonErr.message.includes("JSON")) {
                throw jsonErr;
              }
            }
          }
        }

        if (accumulatedReport) {
          setAuditHistory((prev) => [
            {
              title: paperName,
              arxivId: payload.arxivId,
              report: accumulatedReport,
              timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
            },
            ...prev.slice(0, 8),
          ]);
        }
      } else {
        let data: any = {};
        if (contentType.includes("application/json")) {
          data = await response.json().catch(() => ({}));
        } else {
          const text = await response.text().catch(() => "");
          throw new Error(text.slice(0, 200) || `Server returned error (${response.status})`);
        }

        if (!response.ok) {
          throw new Error(data.error || `Technical audit failed with status ${response.status}`);
        }

        const generatedReport = data.report || "";
        setReport(generatedReport);

        setAuditHistory((prev) => [
          {
            title: paperName,
            arxivId: payload.arxivId,
            report: generatedReport,
            timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          },
          ...prev.slice(0, 8),
        ]);
      }
    } catch (err: any) {
      console.error("Audit error:", err);
      setErrorMessage(err.message || "Failed to audit research paper. Please try again.");
    } finally {
      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);
      setIsLoading(false);
      setLoadingStep("");
    }
  };

  const handleRetry = () => {
    if (lastPayload) {
      handleAuditRequest(lastPayload);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800 flex flex-col font-sans">
      {/* Clean Light Header */}
      <header className="sticky top-0 z-50 border-b border-slate-200 bg-white/90 backdrop-blur-md px-4 sm:px-6 py-3">
        <div className="max-w-6xl mx-auto flex items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center font-bold text-white text-sm shadow-sm">
              <BookOpen className="w-4 h-4" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold text-slate-900 leading-tight">
                AI Paper Auditor
              </h1>
              <p className="text-xs text-slate-500 hidden sm:block">
                Instant technical analysis & mathematics extraction
              </p>
            </div>
          </div>

          {/* Quick History Switcher */}
          {auditHistory.length > 1 && (
            <div className="flex items-center gap-1.5 text-xs text-slate-600">
              <History className="w-3.5 h-3.5 text-slate-400" />
              <span className="hidden sm:inline text-slate-500 font-medium">Recent:</span>
              <div className="flex items-center gap-1">
                {auditHistory.slice(0, 3).map((item, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setReport(item.report);
                      setCurrentPaperTitle(item.title);
                      setCurrentArxivId(item.arxivId);
                    }}
                    className="px-2.5 py-1 rounded-md bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium truncate max-w-[120px] transition-colors"
                    title={item.title}
                  >
                    {item.title}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </header>

      {/* Main Workspace Container */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Error notification banner */}
        {errorMessage && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
            <div className="flex items-start gap-3">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold text-rose-900 text-xs">
                  Analysis Notice
                </p>
                <p className="text-rose-700 mt-0.5 text-xs">{errorMessage}</p>
              </div>
            </div>
            <div className="flex items-center gap-2 self-end sm:self-auto shrink-0">
              {lastPayload && (
                <button
                  onClick={handleRetry}
                  disabled={isLoading}
                  className="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-medium flex items-center gap-1.5 transition-colors"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Retry
                </button>
              )}
              <button
                onClick={() => setErrorMessage(null)}
                className="px-2.5 py-1.5 rounded-lg text-rose-600 hover:bg-rose-100 text-xs transition-colors"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        {/* Paper Input & Selection Panel */}
        <PaperInputBar onAudit={handleAuditRequest} isLoading={isLoading} />

        {/* Loading State when no content has arrived yet */}
        {isLoading && !report && (
          <div className="bg-white rounded-xl border border-slate-200 p-8 shadow-sm text-center space-y-3">
            <div className="inline-flex p-3 rounded-full bg-indigo-50 text-indigo-600">
              <Sparkles className="w-6 h-6 animate-spin" />
            </div>
            <div className="space-y-1">
              <h3 className="text-base font-bold text-slate-900">
                Auditing Research Paper...
              </h3>
              <p className="text-xs sm:text-sm text-slate-500">{loadingStep}</p>
            </div>
            <div className="max-w-xs mx-auto w-full bg-slate-100 rounded-full h-1.5 overflow-hidden">
              <div className="h-full bg-indigo-600 animate-[pulse_1s_infinite] w-full"></div>
            </div>
          </div>
        )}

        {/* Live Streaming or Completed Audit Results View */}
        {report && (
          <div className="space-y-3">
            {isLoading && (
              <div className="flex items-center justify-between px-4 py-2.5 rounded-lg bg-indigo-50 border border-indigo-200 text-xs text-indigo-800 font-medium animate-pulse">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-3.5 h-3.5 text-indigo-600 animate-spin" />
                  <span>Streaming technical audit live in real-time...</span>
                </div>
                <span className="text-indigo-600 text-[11px]">Generating next section</span>
              </div>
            )}
            <ReportView
              report={report}
              paperTitle={currentPaperTitle}
              arxivId={currentArxivId}
              onReset={() => {
                window.scrollTo({ top: 0, behavior: "smooth" });
              }}
            />
          </div>
        )}
      </main>

      {/* Clean Light Footer */}
      <footer className="bg-white border-t border-slate-200 py-4 px-4 sm:px-6 text-center text-xs text-slate-500">
        <div className="max-w-6xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>AI Research Paper Auditor • Factual Technical Extraction</span>
          <span className="text-slate-400">5-Section Rubric: Abstract, Architecture & Math, Data, Benchmarks, Systems Bottlenecks</span>
        </div>
      </footer>
    </div>
  );
}
