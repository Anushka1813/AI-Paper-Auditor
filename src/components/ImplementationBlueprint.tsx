import React, { useState, useEffect } from "react";
import { Code2, Copy, Check, Sparkles, Loader2, Play, Terminal, Cpu, FileCode } from "lucide-react";
import { SAMPLE_CODE_STUBS } from "../data/sampleCodeStubs";

interface ImplementationBlueprintProps {
  paperTitle: string;
  arxivId?: string;
  report: string;
}

export const ImplementationBlueprint: React.FC<ImplementationBlueprintProps> = ({
  paperTitle,
  arxivId,
  report,
}) => {
  const [selectedFramework, setSelectedFramework] = useState<string>("PyTorch 2.x");
  const [code, setCode] = useState<string>("");
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [copied, setCopied] = useState<boolean>(false);

  // Check if we have an instant pre-compiled code stub
  useEffect(() => {
    const cleanId = arxivId ? arxivId.match(/(\d{4}\.\d{4,5})/)?.[1] || arxivId.trim() : "";
    if (cleanId && SAMPLE_CODE_STUBS[cleanId]) {
      setCode(SAMPLE_CODE_STUBS[cleanId].code);
    } else {
      // Default fallback or prompt generation
      setCode(`# PyTorch 2.x Module Blueprint for ${paperTitle || "Research Architecture"}
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResearchModelLayer(nn.Module):
    """
    Architecture extracted from: ${paperTitle || "Research Paper"}
    Shapes:
      x: [Batch, SeqLen, HiddenDim]
      returns: [Batch, SeqLen, HiddenDim]
    """
    def __init__(self, d_model: int = 4096, n_heads: int = 32, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / (self.head_dim ** 0.5)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, S, D = x.shape
        
        # [B, S, D] -> [B, H, S, d_k]
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product: [B, H, S, S]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
            
        weights = F.softmax(attn, dim=-1)
        weights = self.dropout(weights)

        # Context aggregation: [B, H, S, d_k] -> [B, S, D]
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)

if __name__ == "__main__":
    # Shape verification test
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(2, 512, 4096, device=device)
    layer = ResearchModelLayer(d_model=4096, n_heads=32).to(device)
    out = layer(x)
    print(f"Input shape: {x.shape} -> Output shape: {out.shape}")
    assert out.shape == x.shape, "Shape mismatch in forward pass"
`);
    }
  }, [arxivId, paperTitle]);

  const handleGenerateCustomCode = async () => {
    setIsGenerating(true);
    try {
      const res = await fetch("/api/generate-implementation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paperTitle,
          report,
          targetFramework: selectedFramework,
        }),
      });

      if (!res.ok) throw new Error("Failed to generate code blueprint");
      const data = await res.json();
      if (data.code) {
        // Strip markdown backticks if returned as ```python ... ```
        const cleanCode = data.code.replace(/^```[a-zA-Z]*\n/, "").replace(/\n```$/, "");
        setCode(cleanCode);
      }
    } catch (err: any) {
      alert("Could not generate code blueprint: " + err.message);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 sm:p-6 space-y-4">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
        <div>
          <div className="flex items-center gap-2">
            <Terminal className="w-5 h-5 text-indigo-600" />
            <h3 className="text-base font-bold text-slate-900">
              PyTorch / Triton Implementation Blueprint
            </h3>
          </div>
          <p className="text-xs sm:text-sm text-slate-500 mt-0.5">
            Production tensor layer stubs, shapes annotations, and numerical stability routines for this paper.
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <select
            value={selectedFramework}
            onChange={(e) => setSelectedFramework(e.target.value)}
            className="text-xs px-2.5 py-1.5 rounded-lg bg-slate-100 border border-slate-200 text-slate-700 font-medium focus:outline-none"
          >
            <option value="PyTorch 2.x">PyTorch 2.x (Standard)</option>
            <option value="PyTorch + PEFT / LoRA">PyTorch + PEFT / LoRA</option>
            <option value="Triton GPU Kernel">Triton GPU Kernel</option>
            <option value="vLLM Custom Model Worker">vLLM Custom Worker</option>
          </select>

          <button
            onClick={handleGenerateCustomCode}
            disabled={isGenerating}
            className="text-xs px-3 py-1.5 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-700 border border-indigo-200 font-semibold flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            {isGenerating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            <span>Regenerate Blueprint</span>
          </button>

          <button
            onClick={handleCopy}
            className="text-xs px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium flex items-center gap-1.5 transition-colors"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copied ? "Copied" : "Copy Code"}</span>
          </button>
        </div>
      </div>

      {/* Code Editor / Viewer */}
      <div className="rounded-xl border border-slate-800 bg-slate-950 overflow-hidden shadow-inner font-mono text-xs">
        <div className="flex items-center justify-between px-4 py-2 bg-slate-900 border-b border-slate-800 text-slate-400">
          <span className="flex items-center gap-2">
            <FileCode className="w-3.5 h-3.5 text-indigo-400" />
            <span>implementation.py</span>
          </span>
          <span className="text-[11px] text-slate-500">Python 3.10+ / PyTorch 2.x</span>
        </div>
        <textarea
          value={code}
          onChange={(e) => setCode(e.target.value)}
          rows={22}
          className="w-full p-4 bg-slate-950 text-slate-100 font-mono text-xs leading-relaxed focus:outline-none resize-y border-none"
          spellCheck={false}
        />
      </div>

      <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-600 flex items-center justify-between">
        <span>Includes tensor dimensions in comments on every transform: <code>[Batch, Heads, SeqLen, HeadDim]</code></span>
        <span className="font-mono text-[11px] text-indigo-600">torch.compile ready</span>
      </div>
    </div>
  );
};
