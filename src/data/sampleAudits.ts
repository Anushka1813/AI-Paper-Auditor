export const SAMPLE_AUDITS: Record<string, string> = {
  "1706.03762": `### 1. Abstract & Core Contribution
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
    *   *Implementation Impact:* For a $70\\text{B}$ parameter model with $8\\text{k}$ context window, GQA (e.g., 8 KV heads vs 64 Query heads) reduces KV-cache memory consumption by $8\\times$ ($87.5\\%$ reduction in VRAM per user session), allowing batch sizes during production deployment to scale from $b=4$ to $b=32$ on an 8x H100 node with zero degradation in empirical perplexity.`,

  "2106.09685": `### 1. Abstract & Core Contribution
*   **The Problem:** Full fine-tuning of Large Language Models (LLMs) like GPT-3 (175B parameters) requires updating and storing gradients and optimizer states (AdamW momentum and variance) for all parameters. This incurs prohibitive memory overhead ($16\\times$ model size in GB) and massive storage requirements for each downstream deployment checkpoint.
*   **The Novelty:** **LoRA (Low-Rank Adaptation)** freezes the pre-trained model weights $W_0 \\in \\mathbb{R}^{d \\times k}$ and injects trainable rank decomposition matrices into the Transformer layers by constraining parameter updates to a low intrinsic dimension: $W = W_0 + \\Delta W = W_0 + B A$, where $B \\in \\mathbb{R}^{d \\times r}$ and $A \\in \\mathbb{R}^{r \\times k}$ with rank $r \\ll \\min(d, k)$.

### 2. Architecture & Algorithmic Design
*   **Model Framework:** LoRA is applied specifically to multi-head attention weight matrices ($W_q, W_k, W_v, W_o$) while freezing feed-forward network (FFN) weights. During forward propagation, the input $x$ is multiplied by both the frozen weight and the low-rank adapter:
    $$h = W_0 x + \\Delta W x = W_0 x + \\frac{\\alpha}{r} B A x$$
*   **Mathematical Formulations:**
    *   **Low-Rank Decomposition:**
        $$\\Delta W = \\frac{\\alpha}{r} (B \\cdot A)$$
        where $A \\sim \\mathcal{N}(0, \\sigma^2)$ is initialized with Gaussian noise and $B = 0$ is initialized to zero, ensuring $\\Delta W = 0$ at the start of training.
    *   **Scaling Factor:** $\\frac{\\alpha}{r}$ is a constant scaling factor where $\\alpha$ is a tunable hyperparameter. Setting $\\alpha$ constant eliminates the need to retune learning rates when varying rank $r$.
    *   **Inference Folding (Zero Latency Overhead):** During production deployment, adapter weights can be statically fused directly into pre-trained weights without introducing extra graph compute nodes:
        $$W_{\\text{fused}} = W_0 + \\frac{\\alpha}{r} B A$$
*   **Implementation Details:**
    *   **Framework:** PyTorch with DeepSpeed ZeRO-Stage 3.
    *   **Hyperparameters:** Rank $r \\in \\{4, 8, 16\\}$, scaling factor $\\alpha = 16$ or $32$, learning rate $\\eta = 2 \\times 10^{-4}$ with AdamW, linear warmup for 500 steps followed by cosine decay.
    *   **Hardware:** Trained on NVIDIA V100 32GB GPUs.

### 3. Data Pipeline & Preprocessing
*   **Datasets:**
    *   **GLUE Benchmark:** MNLI, SST-2, MRPC, CoLA, QNLI, QQP, RTE, STS-B (Public).
    *   **E2E NLG Challenge:** $42,000$ training examples of structured table-to-text generation.
    *   **WebNLG & DART:** Structured data-to-text generation corpora.
*   **Preprocessing:** Standard Byte-Pair Encoding (BPE) with maximum sequence length 512 for classification and 1024 for natural language generation.

### 4. Evaluation & Benchmarks
The following Markdown table summarizes downstream task performance of LoRA vs. Full Fine-Tuning across GPT-3 175B and RoBERTa-large:

| Method | Target Model | Trainable Params | WikiSQL Acc (%) | MNLI-m Acc (%) | E2E BLEU | Checkpoint Storage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Fine-Tuning** | RoBERTa-large (355M) | 355M (100%) | 84.3 | 90.2 | 45.4 | 1.4 GB / task |
| **BitFit** (Zaken et al.) | RoBERTa-large (355M) | 0.28M (0.08%) | 83.1 | 88.8 | 44.1 | 1.1 MB / task |
| **Prefix-Tuning** (Li et al.) | RoBERTa-large (355M) | 0.77M (0.22%) | 83.9 | 89.5 | 45.1 | 3.1 MB / task |
| **LoRA ($r=8$)** | RoBERTa-large (355M) | **0.77M (0.22%)** | **84.4** | **90.6** | **45.6** | **3.1 MB / task** |
| **Full Fine-Tuning** | GPT-3 (175B) | 175B (100%) | 73.8 | 89.9 | 68.2 | 350 GB / task |
| **LoRA ($r=4$)** | GPT-3 (175B) | **18.4M (0.01%)** | **74.2** | **91.1** | **69.3** | **35 MB / task** |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   **Heterogeneous Serving Bottleneck:** While weight folding ($W_0 + \\Delta W$) yields zero inference latency for single-tenant deployments, multi-tenant serving (serving 100 different LoRA adapters simultaneously on the same base model) causes GPU execution divergence and cache thrashing if computed naively.
*   **Real-World Translation & Engineering Improvement:**
    *   **S-LoRA / Punica Segmented GEMM Integration:** Serve thousands of active tenant LoRA adapters concurrently on a single vLLM server by implementing unified memory paging and segmented batched matrix multiplication (BMM) kernels, dynamically applying $\\Delta W_i x$ per sequence batch with $<2\\%$ latency overhead.`,

  "2205.14135": `### 1. Abstract & Core Contribution
*   **The Problem:** Standard exact self-attention algorithms are compute-efficient on paper but memory-bandwidth bound in practice. Materializing intermediate attention matrices $S = QK^T$ and $P = \\text{softmax}(S)$ in High Bandwidth Memory (HBM) incurs $O(N^2)$ slow DRAM read/write roundtrips, causing GPU compute tensor cores to sit idle waiting for memory.
*   **The Novelty:** **FlashAttention** proposes an **IO-aware exact attention algorithm** that computes self-attention in a single GPU kernel launch by tiling inputs across ultra-fast on-chip SRAM, computing softmax online via mathematical normalization rescaling, and recomputing attention during backward pass rather than saving $N \\times N$ activations.

### 2. Architecture & Algorithmic Design
*   **Model Framework:** Operates directly within standard Transformer multi-head self-attention without altering the theoretical mathematical output.
*   **Mathematical Formulations:**
    *   **Standard Attention with DRAM IO:**
        $$S = Q K^T \\in \\mathbb{R}^{N \\times N} \\quad (\\text{HBM Write})$$
        $$P = \\text{softmax}(S) \\in \\mathbb{R}^{N \\times N} \\quad (\\text{HBM Read + Write})$$
        $$O = P V \\in \\mathbb{R}^{N \\times d} \\quad (\\text{HBM Read + Write})$$
    *   **Online Softmax Rescaling Formula:**
        Given blocks $x^{(1)}$ and $x^{(2)}$, track block maximums $m(x)$ and partition sum $\\ell(x)$:
        $$m_{\\text{new}} = \\max(m_1, m_2)$$
        $$\\ell_{\\text{new}} = e^{m_1 - m_{\\text{new}}} \\ell_1 + e^{m_2 - m_{\\text{new}}} \\ell_2$$
        $$O_{\\text{new}} = \\frac{\\ell_1 e^{m_1 - m_{\\text{new}}}}{\\ell_{\\text{new}}} O_1 + \\frac{e^{m_2 - m_{\\text{new}}}}{\\ell_{\\text{new}}} (P_2 V_2)$$
    *   **Memory IO Complexity:** Reduces HBM memory accesses from $O(N^2)$ to $O(N^2 d^2 M^{-1})$ where $M$ is GPU SRAM capacity ($M \\approx 100\\text{KB} - 256\\text{KB}$ per Streaming Multiprocessor).
*   **Implementation Details:**
    *   **Framework:** Custom fused CUDA C++ kernel using NVIDIA Tensor Cores and CUDA warp shuffle primitives.
    *   **Hardware:** Evaluated on NVIDIA A100-SXM4-40GB/80GB GPUs.

### 3. Data Pipeline & Preprocessing
*   **Datasets:**
    *   **Long Range Arena (LRA):** Path-X, Pathfinder, ListOps, Text, Retrieval, Image (sequence lengths $1024$ to $16384$).
    *   **OpenWebText:** Pre-training GPT-2 (124M to 1.5B parameters) with sequences up to 4096 tokens.

### 4. Evaluation & Benchmarks
The following Markdown table summarizes the speedup and memory savings of FlashAttention vs. PyTorch standard attention:

| Context Length ($N$) | PyTorch Standard Attn (ms) | Megatron-LM (ms) | FlashAttention (ms) | Speedup Factor | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **512** | 0.61 | 0.58 | **0.42** | $1.45\\times$ | 128 MB |
| **1024** | 1.94 | 1.62 | **0.84** | $2.31\\times$ | 256 MB |
| **2048** | 6.82 | 4.88 | **1.92** | $3.55\\times$ | 512 MB |
| **4096** | 25.40 | 16.10 | **5.44** | $4.67\\times$ | 1,024 MB |
| **8192** | 98.60 | 60.20 | **17.80** | **$5.54\\times$** | **2,048 MB ($O(N)$ linear)** |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   **Hardware Register Pressure & Portability:** Hand-crafted CUDA tiling requires precise tuning for each GPU microarchitecture (e.g. SM70 Volta vs. SM80 Ampere vs. SM90 Hopper).
*   **Real-World Translation & Engineering Improvement:**
    *   **FlashDecoding / FlashAttention-3 Integration:** For autoregressive inference decoding where query length $q=1$, utilize FlashDecoding to split the sequence dimension across multiple GPU thread blocks, achieving $>80\\%$ theoretical memory bandwidth utilization on H100 SXM5 systems.`,

  "2412.19437": `### 1. Abstract & Core Contribution
*   **The Problem:** Scaling dense LLMs to over 500B parameters creates immense training compute overhead and severe KV-cache memory exhaustion during production inference. Existing Mixture-of-Experts (MoE) architectures suffer from routing collapse and require fragile auxiliary load-balancing losses that degrade model capability.
*   **The Novelty:** **DeepSeek-V3** introduces an open-source 671B parameter Mixture-of-Experts model (activating 37B parameters per token) with **Multi-Head Latent Attention (MLA)**, an **Auxiliary-Loss-Free load balancing strategy**, and **FP8 mixed-precision training framework** achieving frontier performance at a fraction of pre-training cost ($5.576\\text{M}$ GPU hours).

### 2. Architecture & Algorithmic Design
*   **Model Framework:** Transformer decoder with 61 layers, $d_{\\text{model}}=7168$, 128 routing experts with top-8 routing plus 1 shared expert.
*   **Mathematical Formulations:**
    *   **Multi-Head Latent Attention (MLA) Low-Rank KV Compression:**
        $$c_t^{KV} = W^{DKV} h_t \\in \\mathbb{R}^{d_c}$$
        $$k_t^{C} = W^{UK} c_t^{KV}, \\quad v_t^{C} = W^{UV} c_t^{KV}$$
        where $d_c \\ll d_h \\cdot n_h$, compressing the cached KV representations to low-dimensional vector $c_t^{KV}$ (512 dims), slashing KV cache size by $93.3\\%$.
    *   **Decoupled RoPE:** Key vectors are partitioned into content keys $k_t^C$ and RoPE positional keys $k_t^R$:
        $$k_{t, i} = [W^{UK} c_t^{KV}; \\text{RoPE}(W^{KR} h_t)]$$
    *   **Auxiliary-Loss-Free Load Balancing:** Bias terms $b_i$ are added to router gate scores $s_i = \\text{Softmax}(\\text{TopK}(u_i^T h_t + b_i))$ and dynamically adjusted via error feedback loops without adding penalty gradients to the loss function.
*   **Implementation Details:**
    *   **Precision:** Native FP8 mixed precision for matrix multiplications.
    *   **Hardware Cluster:** 2,048 NVIDIA H800 GPUs interconnected via Dual-Rail InfiniBand.

### 3. Data Pipeline & Preprocessing
*   **Datasets:** 14.8 Trillion high-quality tokens curated across multilingual text, code, mathematics, and synthetic reasoning corpora.

### 4. Evaluation & Benchmarks
The following Markdown table compares DeepSeek-V3 against leading closed and open frontier models:

| Benchmark / Evaluation | DeepSeek-V3 (671B/37B) | Llama-3.1 405B | Qwen-2.5 72B | Claude 3.5 Sonnet | GPT-4o-0513 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MMLU (5-shot)** | **88.5%** | 88.6% | 85.3% | 88.3% | 87.2% |
| **MMLU-Pro** | **75.9%** | 73.3% | 68.4% | 78.0% | 74.8% |
| **GSM8K (8-shot, CoT)** | **89.3%** | 83.5% | 88.3% | 90.3% | 89.2% |
| **MATH 500** | **61.6%** | 49.0% | 55.4% | 60.1% | 56.4% |
| **HumanEval (0-shot)** | **82.6%** | 73.2% | 80.2% | 86.8% | 84.1% |
| **LiveCodeBench** | **40.5%** | 33.7% | 31.1% | 41.4% | 38.8% |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   **All-to-All Dispatch Latency:** Top-8 routing across 128 experts across distributed GPU nodes requires ultra-high bandwidth all-to-all communication.
*   **Real-World Translation & Engineering Improvement:**
    *   **DualPipe Overlapping:** Implement customized DualPipe scheduling to completely overlap the forward and backward all-to-all communication with tensor computation kernels.`,

  "2006.11239": `### 1. Abstract & Core Contribution
*   **The Problem:** Generative models like GANs suffer from training instability and mode collapse, while early likelihood-based autoregressive models or VAEs produce blurry samples or slow generation.
*   **The Novelty:** **Denoising Diffusion Probabilistic Models (DDPM)** introduce a parameterized Markov chain trained using variational inference to generate high-quality images by reversing a gradual forward noise injection process.

### 2. Architecture & Algorithmic Design
*   **Model Framework:** U-Net backbone with Wide-ResNet blocks, self-attention layers at $16 \\times 16$ resolution, and sinusoidal timestep embeddings.
*   **Mathematical Formulations:**
    *   **Forward Diffusion Process ($q$):**
        $$q(x_t | x_{t-1}) = \\mathcal{N}(x_t; \\sqrt{1 - \\beta_t} x_{t-1}, \\beta_t I)$$
        $$q(x_t | x_0) = \\mathcal{N}(x_t; \\sqrt{\\bar{\\alpha}_t} x_0, (1 - \\bar{\\alpha}_t) I) \\quad \\text{where } \\alpha_t = 1 - \\beta_t, \\bar{\\alpha}_t = \\prod_{s=1}^t \\alpha_s$$
    *   **Simplified Training Objective ($L_{\\text{simple}}$):**
        $$L_{\\text{simple}}(\\theta) = \\mathbb{E}_{t, x_0, \\epsilon}\\left[ \\left\\| \\epsilon - \\epsilon_\\theta\\left(\\sqrt{\\bar{\\alpha}_t} x_0 + \\sqrt{1 - \\bar{\\alpha}_t} \\epsilon, t\\right) \\right\\|^2 \\right]$$
*   **Implementation Details:**
    *   Timesteps $T = 1000$, linear variance schedule $\\beta_1 = 10^{-4}$ to $\\beta_T = 0.02$.
    *   Adam optimizer with $lr = 2 \\times 10^{-4}$, EMA decay $0.9999$.

### 3. Data Pipeline & Preprocessing
*   **Datasets:** CIFAR-10 ($50,000$ $32 \\times 32$ images) and LSUN ($256 \\times 256$ Bedrooms, Churches, Cats).

### 4. Evaluation & Benchmarks
The following Markdown table summarizes the generation sample quality of DDPM vs. SOTA GANs:

| Model | Dataset | FID (Unconditional) $\\downarrow$ | Inception Score $\\uparrow$ | NLL (bits/dim) $\\downarrow$ |
| :--- | :--- | :---: | :---: | :---: |
| **PixelCNN** | CIFAR-10 | 65.93 | 4.60 | **3.14** |
| **Progressive GAN** | CIFAR-10 | 8.80 | 8.80 | — |
| **StyleGAN2** | CIFAR-10 | 8.30 | 9.18 | — |
| **DDPM (Linear Schedule)** | CIFAR-10 | **3.17** | **9.46** | 3.75 |
| **DDPM ($L_{\\text{simple}}$)** | LSUN Bedroom (256x256) | **4.90** | — | 3.52 |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   **Inference Latency ($T=1000$ sequential evaluations):** Sampling a single batch requires passing through the full U-Net 1000 times, causing 10-20 second latency per image.
*   **Real-World Translation & Engineering Improvement:**
    *   **DDIM / Flow Matching & Consistency Models:** Replace discrete Langevin sampling with deterministic ODE solvers (DDIM, DPM-Solver++) to reduce sampling steps from $T=1000$ to $N=15-20$ steps without fidelity loss.`,

  "2305.18290": `### 1. Abstract & Core Contribution
*   **The Problem:** Traditional Reinforcement Learning from Human Feedback (RLHF) via PPO requires training a separate reward model, performing online autoregressive rollouts, and tuning delicate value networks, making training unstable and computationally heavy.
*   **The Novelty:** **Direct Preference Optimization (DPO)** analytically solves the constrained RL objective to directly optimize the language policy on human preference pairs $(x, y_w, y_l)$ using a single binary cross-entropy loss without explicit reward modeling or RL exploration loops.

### 2. Architecture & Algorithmic Design
*   **Mathematical Formulations:**
    *   **RLHF Objective:**
        $$\\max_{\\pi_\\theta} \\mathbb{E}_{x \\sim \\mathcal{D}, y \\sim \\pi_\\theta}[r(x, y)] - \\beta D_{\\text{KL}}(\\pi_\\theta(y|x) \\parallel \\pi_{\\text{ref}}(y|x))$$
    *   **DPO Closed-Form Policy Loss:**
        $$\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta; \\pi_{\\text{ref}}) = -\\mathbb{E}_{(x, y_w, y_l)}\\left[\\log \\sigma\\left(\\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)}\\right)\\right]$$
*   **Implementation Details:**
    *   Base models: Pythia-2.8B, Llama-7B.
    *   $\\beta \\in [0.1, 0.5]$, AdamW optimizer with $lr = 5 \\times 10^{-7}$.

### 3. Data Pipeline & Preprocessing
*   **Datasets:** Anthropic HH-RLHF ($160\\text{k}$ prompts) and Stanford Human Preferences (SHP).

### 4. Evaluation & Benchmarks
The following Markdown table summarizes DPO vs. PPO on TL;DR Summarization and Anthropic HH benchmarks:

| Method | Base Model | TL;DR Win Rate vs Ref (%) | Anthropic HH Win Rate (%) | GPU Memory Overhead |
| :--- | :--- | :---: | :---: | :---: |
| **SFT Baseline** | Pythia-2.8B | 50.0% | 50.0% | $1.0\\times$ |
| **PPO (Online RL)** | Pythia-2.8B | 57.2% | 58.4% | $3.5\\times$ (4 models in VRAM) |
| **DPO ($\beta=0.1$)** | Pythia-2.8B | **61.8%** | **62.5%** | **$1.5\\times$ (Reference + Policy)** |
| **DPO ($\beta=0.2$)** | Llama-7B | **67.4%** | **68.1%** | **$1.5\\times$** |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   **Off-policy distribution shift:** DPO fits offline preference datasets; as the policy updates, it may assign probability mass to uncurated tokens outside the reference distribution.
*   **Real-World Translation & Engineering Improvement:**
    *   **Online Iterative DPO / SimPO:** Periodically refresh rejected samples using current policy rollouts to maintain on-policy alignment accuracy.`,

  "1512.03385": `### 1. Abstract & Core Contribution
*   **The Problem:** As deep neural networks increase in depth, accuracy saturates and degrades rapidly due to the degradation problem (higher training error, not overfitting or vanishing gradients).
*   **The Novelty:** **Deep Residual Learning (ResNet)** introduces identity shortcut connections skipping one or more layers, reformulating layers as learning residual functions $\\mathcal{F}(x) = \\mathcal{H}(x) - x$ rather than unreferenced mappings $\\mathcal{H}(x)$.

### 2. Architecture & Algorithmic Design
*   **Mathematical Formulations:**
    $$y = \\mathcal{F}(x, \\{W_i\\}) + x$$
    where $x$ and $y$ are input and output vectors of the residual block.
    For dimension changes, linear projection is applied: $y = \\mathcal{F}(x, \\{W_i\\}) + W_s x$.

### 3. Data Pipeline & Preprocessing
*   **Datasets:** ImageNet 2012 classification dataset (1.28 million training images, 50,000 validation images across 1000 classes).

### 4. Evaluation & Benchmarks
The following Markdown table summarizes the ImageNet error rates across network depths:

| Architecture | Layers | Top-1 Error (%) | Top-5 Error (%) | FLOPs |
| :--- | :---: | :---: | :---: | :---: |
| **VGG-16** | 16 | 28.07 | 9.33 | $15.3 \\times 10^9$ |
| **GoogLeNet** | 22 | — | 9.15 | $1.5 \\times 10^9$ |
| **Plain-34** | 34 | 28.54 | 10.02 | $3.6 \\times 10^9$ |
| **ResNet-34** | 34 | 25.03 | 7.76 | $3.6 \\times 10^9$ |
| **ResNet-50** | 50 | 22.85 | 6.71 | $3.8 \\times 10^9$ |
| **ResNet-101** | 101 | 21.75 | 6.05 | $7.6 \\times 10^9$ |
| **ResNet-152** | 152 | **21.43** | **5.71** | $11.3 \\times 10^9$ |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   Memory footprint during forward training activations is large for 152 layers.
*   **Real-World Translation & Engineering Improvement:**
    *   Utilize activation checkpointing and fused conv-batchnorm-relu kernels for low-latency edge deployment.`,

  "2304.02643": `### 1. Abstract & Core Contribution
*   **The Problem:** Traditional segmentation models are task-specific (e.g. semantic, instance, or panoptic) and require extensive custom training datasets for new domains.
*   **The Novelty:** **Segment Anything Model (SAM)** introduces a foundation model for promptable image segmentation trained on the massive SA-1B dataset (11M images, 1B masks) capable of zero-shot transfer via point, box, or freeform text prompts.

### 2. Architecture & Algorithmic Design
*   **Model Framework:** Decoupled architecture comprising: (1) Heavy Vision Transformer (ViT) Image Encoder executed once per image, (2) Prompt Encoder for points/boxes/masks, and (3) Lightweight Transformer Mask Decoder running in ~50ms in browser/edge.

### 3. Data Pipeline & Preprocessing
*   **Datasets:** SA-1B dataset with 11 million diverse, high-resolution licensed images and 1.1 billion automatically generated masks.

### 4. Evaluation & Benchmarks
The following Markdown table summarizes zero-shot point-prompted mask evaluation (mIoU) on 23 diverse datasets:

| Model Architecture | Zero-Shot 1-Point mIoU | Zero-Shot 5-Point mIoU | Zero-Shot Box mIoU | Mask Decoder Latency |
| :--- | :---: | :---: | :---: | :---: |
| **RITM** | 52.4 | 65.1 | 72.3 | ~150 ms |
| **SimpleClick** | 54.1 | 66.8 | 74.0 | ~140 ms |
| **FocalClick** | 51.8 | 64.2 | 71.9 | ~90 ms |
| **SAM (ViT-B)** | 58.1 | 71.2 | 78.4 | **~35 ms** |
| **SAM (ViT-H)** | **61.5** | **74.6** | **81.5** | **~50 ms** |

### 5. Critical Critique & Translation to Practice
*   **Computational Overheads & Deployment Bottlenecks:**
    *   The ViT-H image encoder is computationally heavy (632M parameters) and takes ~250ms on an A100 GPU per image.
*   **Real-World Translation & Engineering Improvement:**
    *   **MobileSAM / FastSAM:** Distill the ViT-H image encoder into lightweight TinyViT or YOLOv8 backbone, reducing encoder compute by $50\\times$ and enabling real-time 60 FPS mobile execution.`
};
