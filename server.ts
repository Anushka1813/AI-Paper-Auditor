import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

// Increase payload limit for PDF base64 / large paper text
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ extended: true, limit: "50mb" }));

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY environment variable is missing");
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

const AUDIT_SYSTEM_INSTRUCTION = `You are a Principal AI Researcher, Staff ML Systems Architect, and Rigorous Technical Auditor.
Analyze the research paper with high technical density, mathematical precision, and zero conversational filler.
Respond strictly in this exact 5-section markdown structure:

### 1. Abstract & Core Contribution
* **The Problem:** Concise, razor-sharp breakdown of prior art limitations and exact technical bottlenecks.
* **The Novelty:** Primary contribution and why it works mathematically and systems-wise.

### 2. Architecture & Algorithmic Design
* **Model Framework:** Architecture breakdown with explicit tensor dimension annotations (e.g. $[B, S, D] \rightarrow [B, H, S, d_k]$).
* **Mathematical Formulations:** Primary loss/objective/score formulas in standard LaTeX ($ or $$) with parameter definitions.
* **Implementation Details:** Frameworks, key hyperparameters (learning rate, optimizer, batch size), precision (BF16/FP8), and hardware setup.

### 3. Data Pipeline & Preprocessing
* **Datasets:** Dataset names, sample/token/image sizes, curation strategy, public vs proprietary.
* **Preprocessing:** Tokenization (BPE/SentencePiece), normalization, augmentations, and filtering.

### 4. Evaluation & Benchmarks
Markdown table comparing the proposed model against key baselines on primary empirical metrics (e.g., MMLU, BLEU, Accuracy, Latency, Perplexity).

### 5. Critical Critique & Translation to Practice
* **Computational Overheads & Bottlenecks:** Memory bandwidth, KV cache scaling, communication overhead, or kernel bottlenecks.
* **Real-World Translation:** Actionable production optimization (e.g., Triton kernel fusion, speculative decoding, INT4/FP8 quantization).

Rules:
- High information density, concise bullets, zero conversational filler.
- Standard LaTeX enclosed in $ or $$ for mathematical formulas.
- Valid markdown table in Section 4.`;

import { SAMPLE_AUDITS } from "./src/data/sampleAudits";

// Robust Gemini execution helper with automatic fast failover across models
async function executeWithRetryAndFallback<T>(
  operation: (modelName: string) => Promise<T>,
  preferredModels: string[] = [
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-3.7-flash",
    "gemini-3.1-pro-preview",
  ]
): Promise<{ result: T; usedModel: string }> {
  let lastError: any = null;

  for (const model of preferredModels) {
    try {
      console.log(`[Gemini Request] Invoking ${model}...`);
      const result = await operation(model);
      return { result, usedModel: model };
    } catch (err: any) {
      lastError = err;
      const errMsg = (err?.message || JSON.stringify(err)).toLowerCase();
      console.warn(`[Gemini Warning] Model ${model} failed: ${err?.message || err}`);

      const shouldSwitchModelImmediately =
        errMsg.includes("429") ||
        errMsg.includes("resource_exhausted") ||
        errMsg.includes("quota") ||
        errMsg.includes("rate limit") ||
        errMsg.includes("503") ||
        errMsg.includes("404") ||
        errMsg.includes("400") ||
        errMsg.includes("not found") ||
        errMsg.includes("high demand") ||
        errMsg.includes("unavailable") ||
        errMsg.includes("overloaded");

      // On quota exhaustion, 503 high demand, or unavailable model, immediately advance to the next model
      if (shouldSwitchModelImmediately) {
        console.log(`[Gemini Failover] ${model} unavailable or quota exceeded. Seamlessly switching to next model...`);
        continue;
      }

      // For other transient network errors, do one quick retry
      const isTransient =
        errMsg.includes("timeout") ||
        errMsg.includes("econnreset");

      if (isTransient) {
        try {
          console.log(`[Gemini Retry] Quick retry on ${model}...`);
          await new Promise((res) => setTimeout(res, 300));
          const retryResult = await operation(model);
          return { result: retryResult, usedModel: model };
        } catch (retryErr: any) {
          lastError = retryErr;
          console.warn(`[Gemini Warning] Retry on ${model} failed, advancing to fallback model.`);
        }
      }
    }
  }

  throw lastError || new Error("All Gemini models were unavailable or returned errors.");
}

// Health check
app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", timestamp: new Date().toISOString() });
});

// ArXiv metadata & summary fetcher helper
app.post("/api/fetch-arxiv", async (req, res) => {
  try {
    const { arxivId } = req.body;
    if (!arxivId) {
      return res.status(400).json({ error: "ArXiv ID is required" });
    }

    // Clean ArXiv ID (e.g., '2302.13971' or 'arxiv.org/abs/2302.13971')
    const match = arxivId.match(/(\d{4}\.\d{4,5}(?:v\d+)?)/i);
    const cleanId = match ? match[1] : arxivId.trim();

    const response = await fetch(`http://export.arxiv.org/api/query?id_list=${cleanId}`);
    if (!response.ok) {
      throw new Error(`ArXiv API error: ${response.statusText}`);
    }

    const xml = await response.text();
    
    // Simple XML parse for title and summary
    const titleMatch = xml.match(/<title>([\s\S]*?)<\/title>/g);
    const summaryMatch = xml.match(/<summary>([\s\S]*?)<\/summary>/);
    const authorsMatch = xml.match(/<author>[\s\S]*?<name>([\s\S]*?)<\/name>[\s\S]*?<\/author>/g);
    const publishedMatch = xml.match(/<published>([\s\S]*?)<\/published>/);

    // Filter out feed title (first one is feed title)
    const title = titleMatch && titleMatch.length > 1 ? titleMatch[1].replace(/<\/?title>/g, "").trim().replace(/\s+/g, " ") : "Unknown Paper Title";
    const summary = summaryMatch ? summaryMatch[1].replace(/<\/?summary>/g, "").trim() : "";
    const published = publishedMatch ? publishedMatch[1].replace(/<\/?published>/g, "").trim() : "";
    
    const authors = (authorsMatch || []).map(a => {
      const name = a.match(/<name>(.*?)<\/name>/);
      return name ? name[1].trim() : "";
    }).filter(Boolean);

    const pdfUrl = `https://arxiv.org/pdf/${cleanId}.pdf`;

    res.json({
      id: cleanId,
      title,
      summary,
      published,
      authors,
      pdfUrl,
      arxivUrl: `https://arxiv.org/abs/${cleanId}`
    });
  } catch (error: any) {
    console.error("Fetch ArXiv error:", error);
    res.status(500).json({ error: error.message || "Failed to fetch ArXiv metadata" });
  }
});

// Audit Research Paper
app.post("/api/audit-paper", async (req, res) => {
  const { paperText, pdfBase64, paperTitle, arxivId, focusArea, forceFresh, stream = true } = req.body;

  if (!paperText && !pdfBase64 && !paperTitle && !arxivId) {
    return res.status(400).json({ error: "Please provide a paper text, PDF document, ArXiv ID, or paper title" });
  }

  // Check if we have pre-compiled verified audit for seminal papers
  const cleanArxiv = arxivId ? arxivId.match(/(\d{4}\.\d{4,5})/)?.[1] || arxivId.trim() : null;
  let cachedAudit = cleanArxiv && SAMPLE_AUDITS[cleanArxiv] ? SAMPLE_AUDITS[cleanArxiv] : null;

  if (!cachedAudit && paperTitle) {
    const titleLower = paperTitle.toLowerCase();
    if (titleLower.includes("attention is all you need") || titleLower.includes("vaswani") || titleLower.includes("transformer")) {
      cachedAudit = SAMPLE_AUDITS["1706.03762"];
    } else if (titleLower.includes("lora") || titleLower.includes("low-rank adaptation")) {
      cachedAudit = SAMPLE_AUDITS["2106.09685"];
    } else if (titleLower.includes("flashattention") || titleLower.includes("fast and memory-efficient")) {
      cachedAudit = SAMPLE_AUDITS["2205.14135"];
    } else if (titleLower.includes("deepseek-v3") || titleLower.includes("deepseek v3") || titleLower.includes("multi-head latent attention")) {
      cachedAudit = SAMPLE_AUDITS["2412.19437"];
    } else if (titleLower.includes("ddpm") || titleLower.includes("denoising diffusion")) {
      cachedAudit = SAMPLE_AUDITS["2006.11239"];
    } else if (titleLower.includes("dpo") || titleLower.includes("direct preference optimization")) {
      cachedAudit = SAMPLE_AUDITS["2305.18290"];
    } else if (titleLower.includes("resnet") || titleLower.includes("deep residual")) {
      cachedAudit = SAMPLE_AUDITS["1512.03385"];
    } else if (titleLower.includes("segment anything") || (titleLower.includes("sam") && titleLower.includes("segment"))) {
      cachedAudit = SAMPLE_AUDITS["2304.02643"];
    }
  }

  // Instant fast-path: If it's a seminal archive paper and no custom PDF/text is provided, return immediately in <50ms
  if (cachedAudit && !pdfBase64 && !paperText && !focusArea && !forceFresh) {
    console.log(`[Fast-Path] Instant retrieval from verified seminal archive for: ${paperTitle || cleanArxiv}`);
    if (stream) {
      res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.write(`data: ${JSON.stringify({ chunk: cachedAudit })}\n\n`);
      res.write(`data: ${JSON.stringify({ done: true, model: "verified-seminal-archive (instant)" })}\n\n`);
      res.end();
      return;
    }
    return res.json({
      report: cachedAudit,
      timestamp: new Date().toISOString(),
      model: "verified-seminal-archive (instant)",
    });
  }

  if (stream) {
    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
  }

  try {
    const ai = getGeminiClient();

    let contents: any;
    let promptIntro = `Please act as an Expert AI Researcher and Technical Auditor. Perform a deep, rigorous technical audit of this research paper.`;
    if (focusArea) {
      promptIntro += ` Pay special analytical attention to: ${focusArea}.`;
    }

    if (pdfBase64) {
      // PDF inline part
      const cleanBase64 = pdfBase64.includes(",") ? pdfBase64.split(",")[1] : pdfBase64;
      contents = [
        {
          inlineData: {
            mimeType: "application/pdf",
            data: cleanBase64,
          },
        },
        {
          text: `${promptIntro}\n\nAnalyze this attached research paper PDF thoroughly according to the required 5-section technical audit framework.`,
        },
      ];
    } else if (paperText) {
      contents = `${promptIntro}\n\nHere is the paper content / abstract / excerpts:\n\n"""\n${paperText}\n"""\n\nPerform the strict 5-section technical audit.`;
    } else if (arxivId || paperTitle) {
      contents = `${promptIntro}\n\nPaper identifier/title: ${paperTitle || arxivId}\n\nRetrieve all known mathematical formulations, empirical benchmark tables, architecture specifications, dataset pipeline details, and systems bottlenecks for this paper and perform the strict 5-section technical audit.`;
    }

    const preferredModels = [
      "gemini-3.1-flash-lite",
      "gemini-flash-latest",
      "gemini-3.7-flash",
      "gemini-3.1-pro-preview",
    ];

    let fullText = "";
    let streamSuccess = false;
    let usedModelName = "";

    for (const model of preferredModels) {
      try {
        console.log(`[Gemini Stream] Connecting to ${model}...`);
        const streamResult = await ai.models.generateContentStream({
          model,
          contents,
          config: {
            systemInstruction: AUDIT_SYSTEM_INSTRUCTION,
            temperature: 0.2,
          },
        });

        usedModelName = model;
        for await (const chunk of streamResult) {
          const text = chunk.text || "";
          if (text) {
            fullText += text;
            if (stream) {
              res.write(`data: ${JSON.stringify({ chunk: text })}\n\n`);
            }
          }
        }

        streamSuccess = true;
        break;
      } catch (streamErr: any) {
        console.warn(`[Gemini Stream Warning] Model ${model} failed during stream:`, streamErr?.message || streamErr);
        if (fullText.length > 0) {
          break;
        }
      }
    }

    if (!streamSuccess && !fullText) {
      throw new Error("Unable to complete paper audit across available AI models. Please try again.");
    }

    if (stream) {
      res.write(`data: ${JSON.stringify({ done: true, model: usedModelName, fullText })}\n\n`);
      res.end();
      return;
    }

    res.json({
      report: fullText,
      timestamp: new Date().toISOString(),
      model: usedModelName,
    });
  } catch (error: any) {
    console.error("Audit paper error with Gemini models:", error);

    // If API failed and we have a cached seminal audit, use it seamlessly
    if (cachedAudit) {
      console.log(`[Failover] Serving verified seminal audit for: ${paperTitle || cleanArxiv}`);
      if (stream) {
        res.write(`data: ${JSON.stringify({ chunk: cachedAudit })}\n\n`);
        res.write(`data: ${JSON.stringify({ done: true, model: "verified-seminal-archive" })}\n\n`);
        res.end();
        return;
      }
      return res.json({
        report: cachedAudit,
        timestamp: new Date().toISOString(),
        model: "verified-seminal-archive",
      });
    }

    if (stream) {
      res.write(`data: ${JSON.stringify({ error: error.message || "Failed to audit research paper" })}\n\n`);
      res.end();
      return;
    }

    const isDemandError = error?.message?.includes("503") || error?.message?.includes("high demand") || error?.message?.includes("UNAVAILABLE");
    res.status(503).json({
      error: isDemandError
        ? "AI model services are currently experiencing high demand. Automatic retry initiated; please click 'Retry Analysis' or try again in a few seconds."
        : (error.message || "Failed to audit research paper"),
      isTemporary: true
    });
  }
});

// Interactive follow-up Q&A with the Technical Auditor
app.post("/api/auditor-qa", async (req, res) => {
  const { report, question, conversationHistory } = req.body;
  if (!question) {
    return res.status(400).json({ error: "Question is required" });
  }

  try {
    const ai = getGeminiClient();

    const systemPrompt = `You are a Principal AI Researcher and Technical Auditor. You have just completed an in-depth audit of a technical paper with the following report:

=== AUDIT REPORT START ===
${report || "No previous report context provided."}
=== AUDIT REPORT END ===

Answer the user's technical follow-up questions with rigorous mathematical and architectural depth. Use standard LaTeX ($ for inline, $$ for block equations) and provide concrete implementation code (PyTorch/CUDA/Triton/JAX) or hardware calculations when relevant. Keep your explanations direct, authoritative, and practical.`;

    const { result } = await executeWithRetryAndFallback(async (modelName) => {
      const chat = ai.chats.create({
        model: modelName,
        config: {
          systemInstruction: systemPrompt,
          temperature: 0.3,
        },
      });

      return await chat.sendMessage({
        message: question,
      });
    });

    res.json({
      answer: result.text || "",
    });
  } catch (error: any) {
    console.error("Auditor QA error:", error);
    res.status(500).json({
      error: error.message || "Failed to process question. Please try again.",
      isTemporary: true
    });
  }
});

// Implementation Blueprint Generator for ML Systems Engineers
app.post("/api/generate-implementation", async (req, res) => {
  const { report, paperTitle, targetFramework } = req.body;
  if (!report && !paperTitle) {
    return res.status(400).json({ error: "Report or paper title required" });
  }

  try {
    const ai = getGeminiClient();
    const systemPrompt = `You are a Principal AI Frameworks & GPU Kernel Engineer. 
Given a research paper audit, write a complete, production-ready, clean, well-commented ${targetFramework || "PyTorch 2.x / Triton"} implementation of the core architectural module, mathematical layer, or loss function.

Requirements:
- Explicit tensor dimensions in comments on every line (e.g. # [B, S, D] -> [B, H, S, d_k])
- Clean docstrings with parameter definitions matching the paper's LaTeX math
- Numerical stability safeguards (e.g., clamp, epsilons, log-sum-exp tricks)
- Include a minimal __main__ test block verifying shape correctness with torch.randn
- Markdown code block formatted with proper language tags`;

    const userPrompt = `Target Paper: ${paperTitle}
Paper Audit Excerpt:
${report ? report.substring(0, 3000) : "Generate implementation for " + paperTitle}

Please write the production implementation code.`;

    const { result } = await executeWithRetryAndFallback(async (modelName) => {
      return await ai.models.generateContent({
        model: modelName,
        contents: userPrompt,
        config: {
          systemInstruction: systemPrompt,
          temperature: 0.2,
        },
      });
    });

    res.json({
      code: result.text || "",
    });
  } catch (error: any) {
    console.error("Generate implementation error:", error);
    res.status(500).json({
      error: error.message || "Failed to generate implementation code.",
    });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Research Auditor Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
