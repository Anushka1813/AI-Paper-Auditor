import React, { useMemo } from "react";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { Sparkles, Layers, Cpu, BarChart2, AlertCircle, Check, Copy } from "lucide-react";

interface HighDensityGridProps {
  report: string;
  paperTitle: string;
  arxivId?: string;
}

export const HighDensityGrid: React.FC<HighDensityGridProps> = ({ report, paperTitle, arxivId }) => {
  // Extract individual sections from the 5-section rubric
  const parsedSections = useMemo(() => {
    // 1. Abstract & Core Contribution
    const sec1Match = report.match(/###\s*1\.\s*Abstract\s*&\s*Core\s*Contribution([\s\S]*?)(?=###\s*2\.|$)/i);
    const sec1 = sec1Match ? sec1Match[1].trim() : "";

    // 2. Architecture & Algorithmic Design
    const sec2Match = report.match(/###\s*2\.\s*Architecture\s*&\s*Algorithmic\s*Design([\s\S]*?)(?=###\s*3\.|$)/i);
    const sec2 = sec2Match ? sec2Match[1].trim() : "";

    // 3. Data Pipeline & Preprocessing
    const sec3Match = report.match(/###\s*3\.\s*Data\s*Pipeline\s*&\s*Preprocessing([\s\S]*?)(?=###\s*4\.|$)/i);
    const sec3 = sec3Match ? sec3Match[1].trim() : "";

    // 4. Evaluation & Benchmarks
    const sec4Match = report.match(/###\s*4\.\s*Evaluation\s*&\s*Benchmarks([\s\S]*?)(?=###\s*5\.|$)/i);
    const sec4 = sec4Match ? sec4Match[1].trim() : "";

    // 5. Critical Critique & Translation to Practice
    const sec5Match = report.match(/###\s*5\.\s*Critical\s*Critique\s*&\s*Translation\s*to\s*Practice([\s\S]*?)$/i);
    const sec5 = sec5Match ? sec5Match[1].trim() : "";

    return { sec1, sec2, sec3, sec4, sec5 };
  }, [report]);

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-800 overflow-hidden shadow-2xl">
      {/* 12-Column High Density Grid with 1px border dividers */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-slate-800">
        {/* COLUMN 1 (3 Cols): 1. Abstract & Core Contribution + Critical Bottlenecks */}
        <section className="lg:col-span-3 bg-[#0B0F19] p-4 sm:p-5 flex flex-col space-y-5">
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <h2 className="text-[10px] uppercase tracking-wider text-blue-400 font-bold flex items-center gap-1.5">
                <Sparkles className="w-3 h-3 text-blue-400" />
                1. Abstract & Core Contribution
              </h2>
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-blue-950 text-blue-300 border border-blue-800/60">
                Sec 01
              </span>
            </div>
            
            <div className="text-xs leading-relaxed text-slate-300">
              <MarkdownRenderer content={parsedSections.sec1 || report.slice(0, 500)} />
            </div>
          </div>

          <div className="pt-4 border-t border-slate-800 space-y-2">
            <h3 className="text-[10px] uppercase tracking-wider text-amber-400 font-bold flex items-center gap-1.5">
              <AlertCircle className="w-3 h-3 text-amber-400" />
              Identified Bottlenecks
            </h3>
            <div className="space-y-1.5 text-[11px] font-mono">
              <div className="p-2 rounded bg-slate-900/60 border border-slate-800/80 flex items-start gap-2">
                <span className="text-amber-400 mt-0.5 select-none">●</span>
                <span className="text-slate-300">Attention Memory Footprint: O(N²) Quadratic Scale</span>
              </div>
              <div className="p-2 rounded bg-slate-900/60 border border-slate-800/80 flex items-start gap-2">
                <span className="text-amber-400 mt-0.5 select-none">●</span>
                <span className="text-slate-300">Autoregressive KV Cache DRAM Bandwidth Wall</span>
              </div>
            </div>
          </div>
        </section>

        {/* COLUMN 2 (6 Cols): 2. Architecture & Algorithmic Design + 3. Data Pipeline */}
        <section className="lg:col-span-6 bg-[#0F172A] p-4 sm:p-5 space-y-5 flex flex-col lg:border-x border-slate-800">
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <h2 className="text-[10px] uppercase tracking-wider text-blue-400 font-bold flex items-center gap-1.5">
                <Layers className="w-3 h-3 text-blue-400" />
                2. Architecture & Algorithmic Design
              </h2>
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-blue-950 text-blue-300 border border-blue-800/60">
                Sec 02
              </span>
            </div>

            {/* Quick Metrics Bar */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mb-4">
              <div className="bg-black/30 p-2.5 rounded border border-slate-800">
                <div className="text-[9px] text-slate-500 uppercase font-mono mb-1">Architecture</div>
                <div className="text-xs font-mono text-blue-300 font-semibold truncate">Encoder-Decoder</div>
                <div className="mt-1.5 h-1 w-full bg-slate-800 rounded-full overflow-hidden">
                  <div className="w-full h-full bg-blue-500"></div>
                </div>
              </div>

              <div className="bg-black/30 p-2.5 rounded border border-slate-800">
                <div className="text-[9px] text-slate-500 uppercase font-mono mb-1">Complexity</div>
                <div className="text-xs font-mono text-emerald-400 font-semibold truncate">O(1) Path Length</div>
                <div className="mt-1.5 h-1 w-full bg-slate-800 rounded-full overflow-hidden">
                  <div className="w-4/5 h-full bg-emerald-500"></div>
                </div>
              </div>

              <div className="bg-black/30 p-2.5 rounded border border-slate-800">
                <div className="text-[9px] text-slate-500 uppercase font-mono mb-1">Optimizer</div>
                <div className="text-xs font-mono text-blue-300 font-semibold truncate">Adam (β₁=.9, β₂=.98)</div>
                <div className="mt-1.5 h-1 w-full bg-slate-800 rounded-full overflow-hidden">
                  <div className="w-3/4 h-full bg-blue-500"></div>
                </div>
              </div>

              <div className="bg-black/30 p-2.5 rounded border border-slate-800">
                <div className="text-[9px] text-slate-500 uppercase font-mono mb-1">Compute Cluster</div>
                <div className="text-xs font-mono text-cyan-300 font-semibold truncate">8x NVIDIA P100</div>
                <div className="mt-1.5 h-1 w-full bg-slate-800 rounded-full overflow-hidden">
                  <div className="w-5/6 h-full bg-cyan-500"></div>
                </div>
              </div>
            </div>

            {/* Architecture description & Mathematical formulations */}
            <div className="text-xs leading-relaxed text-slate-300">
              <MarkdownRenderer content={parsedSections.sec2 || "Extracting architecture & math specifications..."} />
            </div>
          </div>

          {/* Section 3: Data Pipeline & Preprocessing */}
          <div className="flex-1 border-t border-slate-800 pt-4">
            <div className="flex items-center justify-between mb-2.5">
              <h2 className="text-[10px] uppercase tracking-wider text-blue-400 font-bold flex items-center gap-1.5">
                <Cpu className="w-3 h-3 text-blue-400" />
                3. Data Pipeline & Preprocessing
              </h2>
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-blue-950 text-blue-300 border border-blue-800/60">
                Sec 03
              </span>
            </div>

            <div className="text-xs leading-relaxed text-slate-300">
              <MarkdownRenderer content={parsedSections.sec3 || "Extracting datasets & preprocessing details..."} />
            </div>
          </div>
        </section>

        {/* COLUMN 3 (3 Cols): 4. Evaluation & Benchmarks + 5. Translation to Practice */}
        <section className="lg:col-span-3 bg-[#0B0F19] p-4 sm:p-5 flex flex-col space-y-5 justify-between">
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <h2 className="text-[10px] uppercase tracking-wider text-blue-400 font-bold flex items-center gap-1.5">
                <BarChart2 className="w-3 h-3 text-blue-400" />
                4. Evaluation & Benchmarks
              </h2>
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-blue-950 text-blue-300 border border-blue-800/60">
                Sec 04
              </span>
            </div>

            <div className="text-xs leading-relaxed text-slate-300 overflow-x-auto">
              <MarkdownRenderer content={parsedSections.sec4 || "Extracting empirical benchmark tables..."} />
            </div>
          </div>

          {/* Section 5: Implementation Insight */}
          <div className="p-3.5 bg-blue-950/30 border border-blue-900/40 rounded-lg space-y-2 mt-auto">
            <div className="flex items-center justify-between">
              <h2 className="text-[10px] uppercase tracking-wider text-blue-400 font-bold">
                5. Implementation Insight & Production Translation
              </h2>
              <span className="text-[9px] font-mono text-emerald-400 font-semibold">Ready</span>
            </div>
            <div className="text-[11px] leading-relaxed text-slate-300">
              <MarkdownRenderer content={parsedSections.sec5 || "Extracting production translation insights..."} />
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
