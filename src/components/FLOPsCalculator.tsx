import React, { useState, useMemo } from "react";
import { Cpu, Zap, HardDrive, Calculator, Info, Gauge, Server, Activity, CheckCircle2 } from "lucide-react";

interface GPUProfile {
  name: string;
  vramGB: number;
  bandwidthGBps: number;
  tflopsFP16: number;
  tflopsFP8: number;
}

const GPU_PROFILES: Record<string, GPUProfile> = {
  h100: {
    name: "NVIDIA H100 SXM5",
    vramGB: 80,
    bandwidthGBps: 3350,
    tflopsFP16: 989,
    tflopsFP8: 1979,
  },
  a100: {
    name: "NVIDIA A100 SXM4",
    vramGB: 80,
    bandwidthGBps: 2039,
    tflopsFP16: 312,
    tflopsFP8: 624,
  },
  l40s: {
    name: "NVIDIA L40S",
    vramGB: 48,
    bandwidthGBps: 864,
    tflopsFP16: 366,
    tflopsFP8: 733,
  },
  rtx4090: {
    name: "NVIDIA RTX 4090",
    vramGB: 24,
    bandwidthGBps: 1008,
    tflopsFP16: 165,
    tflopsFP8: 330,
  },
};

export const FLOPsCalculator: React.FC = () => {
  const [selectedGpuKey, setSelectedGpuKey] = useState<string>("h100");
  const [paramCountB, setParamCountB] = useState<number>(7); // 7B
  const [layers, setLayers] = useState<number>(32);
  const [hiddenDim, setHiddenDim] = useState<number>(4096);
  const [numHeads, setNumHeads] = useState<number>(32);
  const [numKVHeads, setNumKVHeads] = useState<number>(32); // 32 for MHA, 8 for GQA
  const [contextLength, setContextLength] = useState<number>(4096);
  const [batchSize, setBatchSize] = useState<number>(1);
  const [precisionBytes, setPrecisionBytes] = useState<number>(2); // 2 bytes for FP16/BF16, 1 for FP8

  // Presets
  const applyPreset = (preset: "llama7b" | "llama70b" | "mistral7b" | "deepseek671b") => {
    if (preset === "llama7b") {
      setParamCountB(6.7);
      setLayers(32);
      setHiddenDim(4096);
      setNumHeads(32);
      setNumKVHeads(32);
      setContextLength(4096);
    } else if (preset === "llama70b") {
      setParamCountB(70);
      setLayers(80);
      setHiddenDim(8192);
      setNumHeads(64);
      setNumKVHeads(8); // GQA
      setContextLength(8192);
    } else if (preset === "mistral7b") {
      setParamCountB(7.2);
      setLayers(32);
      setHiddenDim(4096);
      setNumHeads(32);
      setNumKVHeads(8); // GQA
      setContextLength(8192);
    } else if (preset === "deepseek671b") {
      setParamCountB(37); // Active params in MoE
      setLayers(61);
      setHiddenDim(7168);
      setNumHeads(128);
      setNumKVHeads(128); // MLA compressed representation
      setContextLength(16384);
    }
  };

  const gpu = GPU_PROFILES[selectedGpuKey] || GPU_PROFILES.h100;

  const metrics = useMemo(() => {
    // Model Weight Memory: Params * precision (in GB)
    const weightMemoryGB = (paramCountB * 1e9 * precisionBytes) / (1024 ** 3);

    // KV Cache Memory per token: 2 * num_layers * num_kv_heads * (hidden_dim / num_heads) * precisionBytes
    const headDim = hiddenDim / (numHeads || 1);
    const kvCacheBytesPerToken = 2 * layers * numKVHeads * headDim * precisionBytes;
    const kvCacheTotalGB = (kvCacheBytesPerToken * contextLength * batchSize) / (1024 ** 3);

    // Activation overhead: ~ 12%
    const activationOverheadGB = (weightMemoryGB + kvCacheTotalGB) * 0.12;

    // Total VRAM for inference
    const totalVRAM_GB = weightMemoryGB + kvCacheTotalGB + activationOverheadGB;

    // FLOPs per token forward pass = ~ 2 * paramCount
    const flopsPerToken = 2 * paramCountB * 1e9;
    const tflopsPerToken = flopsPerToken / 1e12;

    // Roofline & Memory Bandwidth Wall Analysis
    // In autoregressive decoding (batchSize = 1), we must load all active weights once per token generated.
    // Time per token = max(weight_bytes / bandwidth, compute_time)
    const memoryReadBytesPerToken = paramCountB * 1e9 * precisionBytes + kvCacheBytesPerToken * contextLength;
    const minLatencyMsPerToken = (memoryReadBytesPerToken / (gpu.bandwidthGBps * 1e9)) * 1000;
    const maxThroughputTokPerSec = 1000 / (minLatencyMsPerToken || 0.001);

    // Arithmetic Intensity (FLOPs / Byte loaded)
    const arithmeticIntensity = flopsPerToken / memoryReadBytesPerToken;
    const isMemoryBound = arithmeticIntensity < (gpu.tflopsFP16 * 1e12) / (gpu.bandwidthGBps * 1e9);

    // Max concurrent streams that fit in GPU VRAM
    const freeVRAMForKV = Math.max(0, gpu.vramGB - weightMemoryGB * 1.12);
    const kvPerSequenceGB = (kvCacheBytesPerToken * contextLength) / (1024 ** 3);
    const maxConcurrentStreams = kvPerSequenceGB > 0 ? Math.floor(freeVRAMForKV / kvPerSequenceGB) : 0;

    const fitsInVram = totalVRAM_GB <= gpu.vramGB;

    return {
      weightMemoryGB: weightMemoryGB.toFixed(2),
      kvCacheTotalGB: kvCacheTotalGB.toFixed(2),
      activationOverheadGB: activationOverheadGB.toFixed(2),
      totalVRAM_GB: totalVRAM_GB.toFixed(2),
      tflopsPerToken: tflopsPerToken.toFixed(2),
      kvCacheBytesPerToken: (kvCacheBytesPerToken / 1024).toFixed(1),
      minLatencyMsPerToken: minLatencyMsPerToken.toFixed(2),
      maxThroughputTokPerSec: maxThroughputTokPerSec.toFixed(1),
      arithmeticIntensity: arithmeticIntensity.toFixed(2),
      isMemoryBound,
      maxConcurrentStreams,
      fitsInVram,
      vramUtilizationPct: Math.min(100, (totalVRAM_GB / gpu.vramGB) * 100).toFixed(1),
    };
  }, [paramCountB, layers, hiddenDim, numHeads, numKVHeads, contextLength, batchSize, precisionBytes, gpu]);

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 sm:p-6 space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
        <div>
          <div className="flex items-center gap-2">
            <Calculator className="w-5 h-5 text-indigo-600" />
            <h3 className="text-base font-bold text-slate-900">
              GPU Systems & Roofline Profiler
            </h3>
          </div>
          <p className="text-xs sm:text-sm text-slate-500 mt-0.5">
            Evaluate GPU memory footprint, KV cache scaling, memory bandwidth roofline, and decoding latency floor.
          </p>
        </div>

        {/* Quick Presets */}
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="text-xs text-slate-500 font-medium mr-1">Arch Presets:</span>
          <button
            onClick={() => applyPreset("llama7b")}
            className="text-xs px-2.5 py-1 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium transition-colors"
          >
            Llama-2 7B (MHA)
          </button>
          <button
            onClick={() => applyPreset("mistral7b")}
            className="text-xs px-2.5 py-1 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium transition-colors"
          >
            Mistral 7B (GQA)
          </button>
          <button
            onClick={() => applyPreset("llama70b")}
            className="text-xs px-2.5 py-1 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium transition-colors"
          >
            Llama-3 70B (GQA)
          </button>
          <button
            onClick={() => applyPreset("deepseek671b")}
            className="text-xs px-2.5 py-1 rounded bg-indigo-50 hover:bg-indigo-100 text-indigo-700 border border-indigo-200 font-medium transition-colors"
          >
            DeepSeek-V3 MoE (Active 37B)
          </button>
        </div>
      </div>

      {/* Target GPU Selector */}
      <div className="space-y-2">
        <label className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5">
          <Server className="w-3.5 h-3.5 text-indigo-600" />
          Target GPU Architecture
        </label>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {Object.entries(GPU_PROFILES).map(([key, profile]) => {
            const isSelected = selectedGpuKey === key;
            return (
              <div
                key={key}
                onClick={() => setSelectedGpuKey(key)}
                className={`p-3 rounded-lg border text-left cursor-pointer transition-all ${
                  isSelected
                    ? "bg-indigo-50/70 border-indigo-400 ring-1 ring-indigo-400 shadow-xs"
                    : "bg-white border-slate-200 hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-bold text-slate-900">
                  <span>{profile.name}</span>
                  {isSelected && <CheckCircle2 className="w-3.5 h-3.5 text-indigo-600" />}
                </div>
                <div className="text-[11px] text-slate-500 mt-1 flex flex-col gap-0.5 font-mono">
                  <span>VRAM: {profile.vramGB} GB</span>
                  <span>BW: {profile.bandwidthGBps} GB/s</span>
                  <span>FP16: {profile.tflopsFP16} TFLOPS</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Output Hardware Analysis Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="p-4 rounded-xl bg-indigo-50/60 border border-indigo-100">
          <div className="flex items-center justify-between text-xs text-indigo-700 font-medium">
            <span className="flex items-center gap-1.5">
              <HardDrive className="w-4 h-4 text-indigo-600" />
              Weight Memory
            </span>
          </div>
          <div className="mt-1 text-xl sm:text-2xl font-bold text-indigo-950">
            {metrics.weightMemoryGB} <span className="text-xs font-normal text-indigo-600">GB</span>
          </div>
          <p className="text-[11px] text-indigo-600/80 mt-0.5">Parameters footprint</p>
        </div>

        <div className="p-4 rounded-xl bg-amber-50/60 border border-amber-100">
          <div className="flex items-center justify-between text-xs text-amber-700 font-medium">
            <span className="flex items-center gap-1.5">
              <Zap className="w-4 h-4 text-amber-600" />
              KV Cache
            </span>
          </div>
          <div className="mt-1 text-xl sm:text-2xl font-bold text-amber-950">
            {metrics.kvCacheTotalGB} <span className="text-xs font-normal text-amber-600">GB</span>
          </div>
          <div className="text-[11px] text-amber-700/80 mt-0.5">
            {metrics.kvCacheBytesPerToken} KB / token
          </div>
        </div>

        <div className={`p-4 rounded-xl border ${metrics.fitsInVram ? "bg-cyan-50/60 border-cyan-100" : "bg-rose-50 border-rose-200"}`}>
          <div className="flex items-center justify-between text-xs font-medium">
            <span className={`flex items-center gap-1.5 ${metrics.fitsInVram ? "text-cyan-700" : "text-rose-700"}`}>
              <Cpu className="w-4 h-4" />
              Peak VRAM ({metrics.vramUtilizationPct}%)
            </span>
          </div>
          <div className={`mt-1 text-xl sm:text-2xl font-bold ${metrics.fitsInVram ? "text-cyan-950" : "text-rose-950"}`}>
            {metrics.totalVRAM_GB} <span className="text-xs font-normal text-slate-500">/ {gpu.vramGB} GB</span>
          </div>
          <div className="text-[11px] mt-0.5 text-slate-500">
            {metrics.fitsInVram ? "Fits in GPU VRAM" : "OOM: Exceeds GPU VRAM"}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-emerald-50/60 border border-emerald-100">
          <div className="flex items-center justify-between text-xs text-emerald-700 font-medium">
            <span className="flex items-center gap-1.5">
              <Activity className="w-4 h-4 text-emerald-600" />
              Max Throughput
            </span>
          </div>
          <div className="mt-1 text-xl sm:text-2xl font-bold text-emerald-950">
            {metrics.maxThroughputTokPerSec} <span className="text-xs font-normal text-emerald-600">tok/s</span>
          </div>
          <div className="text-[11px] text-emerald-700/80 mt-0.5">
            Floor: {metrics.minLatencyMsPerToken} ms / token
          </div>
        </div>
      </div>

      {/* Roofline Analysis Banner */}
      <div className="p-3.5 bg-slate-50 rounded-xl border border-slate-200 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3 font-mono">
        <div className="flex items-center gap-2">
          <Gauge className="w-4 h-4 text-indigo-600 shrink-0" />
          <span>
            <strong className="text-slate-800">Arithmetic Intensity:</strong> {metrics.arithmeticIntensity} FLOPs/Byte
            <span className="ml-2 px-2 py-0.5 rounded text-[11px] font-semibold bg-indigo-100 text-indigo-800">
              {metrics.isMemoryBound ? "Memory Bandwidth Bound (HBM Limited)" : "Compute Bound (Tensor Core Limited)"}
            </span>
          </span>
        </div>
        <div className="text-slate-600">
          Max Concurrent Sessions: <strong className="text-slate-900">{metrics.maxConcurrentStreams}</strong>
        </div>
      </div>

      {/* Grid Inputs */}
      <div className="pt-2">
        <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-2.5">
          Model & Serving Hyperparameters
        </h4>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Active Parameters (Billion)
            </label>
            <input
              type="number"
              step="0.1"
              min="0.1"
              value={paramCountB}
              onChange={(e) => setParamCountB(Math.max(0.1, parseFloat(e.target.value) || 0.1))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Precision Format
            </label>
            <select
              value={precisionBytes}
              onChange={(e) => setPrecisionBytes(parseFloat(e.target.value))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            >
              <option value={2}>BF16 / FP16 (2 Bytes)</option>
              <option value={1}>FP8 E4M3/E5M2 (1 Byte)</option>
              <option value={0.5}>INT4 / AWQ / GPTQ (0.5 Bytes)</option>
              <option value={4}>FP32 (4 Bytes)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Context Window (Tokens)
            </label>
            <input
              type="number"
              step="1024"
              min="128"
              value={contextLength}
              onChange={(e) => setContextLength(Math.max(128, parseInt(e.target.value) || 128))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Serving Batch Size
            </label>
            <input
              type="number"
              min="1"
              value={batchSize}
              onChange={(e) => setBatchSize(Math.max(1, parseInt(e.target.value) || 1))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Transformer Layers ({layers})
            </label>
            <input
              type="number"
              min="1"
              value={layers}
              onChange={(e) => setLayers(Math.max(1, parseInt(e.target.value) || 1))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Hidden Dimension (d_model)
            </label>
            <input
              type="number"
              min="128"
              value={hiddenDim}
              onChange={(e) => setHiddenDim(Math.max(128, parseInt(e.target.value) || 128))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Query Attention Heads
            </label>
            <input
              type="number"
              min="1"
              value={numHeads}
              onChange={(e) => setNumHeads(Math.max(1, parseInt(e.target.value) || 1))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              KV Attention Heads (GQA/MQA)
            </label>
            <input
              type="number"
              min="1"
              value={numKVHeads}
              onChange={(e) => setNumKVHeads(Math.max(1, parseInt(e.target.value) || 1))}
              className="w-full px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-800 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>
        </div>
      </div>
    </div>
  );
};
