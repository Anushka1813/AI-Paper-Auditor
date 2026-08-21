import { SamplePaper } from "../types";

export const SAMPLE_PAPERS: SamplePaper[] = [
  {
    id: "attention-is-all-you-need",
    title: "Attention Is All You Need",
    authors: "Vaswani et al. (Google Brain & Google Research)",
    venue: "NeurIPS 2017",
    year: 2017,
    arxivId: "1706.03762",
    category: "LLM & Attention",
    summary: "Proposes the Transformer, a sequence-to-sequence model based entirely on self-attention mechanisms without recurrence or convolutions.",
    keyNovelty: "Multi-Head Scaled Dot-Product Self-Attention discarding sequential recurrent step dependency."
  },
  {
    id: "lora-low-rank-adaptation",
    title: "LoRA: Low-Rank Adaptation of Large Language Models",
    authors: "Edward J. Hu, Yelong Shen, Phillip Wallis, et al. (Microsoft)",
    venue: "ICLR 2022",
    year: 2021,
    arxivId: "2106.09685",
    category: "Fine-Tuning & Efficiency",
    summary: "Freezes pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture.",
    keyNovelty: "Parametric weight updates $\\Delta W = B \\cdot A$ with low intrinsic rank $r \\ll d$, reducing trainable parameters by $10,000\\times$ and GPU memory by $3\\times$."
  },
  {
    id: "flash-attention",
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    authors: "Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré (Stanford)",
    venue: "NeurIPS 2022",
    year: 2022,
    arxivId: "2205.14135",
    category: "LLM & Attention",
    summary: "An exact attention algorithm that computes softmax and attention without materializing the $N \\times N$ intermediate matrix in GPU HBM via tiling and online softmax.",
    keyNovelty: "IO-aware GPU SRAM tiling and online softmax rescaling, reducing HBM read/write memory traffic from $O(N^2)$ to $O(N)$."
  },
  {
    id: "deepseek-v3",
    title: "DeepSeek-V3 Technical Report",
    authors: "DeepSeek-AI Team",
    venue: "ArXiv 2024",
    year: 2024,
    arxivId: "2412.19437",
    category: "LLM & Attention",
    summary: "A 671B parameter Mixture-of-Experts model activating 37B per token, utilizing Multi-Head Latent Attention (MLA) and FP8 mixed-precision training.",
    keyNovelty: "Multi-Head Latent Attention (MLA) compressing KV cache to low-dimensional latent vectors and auxiliary-loss-free load balancing for MoE routing."
  },
  {
    id: "ddpm",
    title: "Denoising Diffusion Probabilistic Models",
    authors: "Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley)",
    venue: "NeurIPS 2020",
    year: 2020,
    arxivId: "2006.11239",
    category: "Generative & Diffusion",
    summary: "Presents high quality image synthesis results using diffusion probabilistic models with variational bound training simplified to score-matching reweighted loss.",
    keyNovelty: "Simplified $\\epsilon$-prediction objective $L_{\\text{simple}}(\\theta) = \\mathbb{E}_{t, x_0, \\epsilon}[\\|\\epsilon - \\epsilon_\\theta(\\sqrt{\\bar{\\alpha}_t}x_0 + \\sqrt{1-\\bar{\\alpha}_t}\\epsilon, t)\\|^2]$."
  },
  {
    id: "dpo",
    title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    authors: "Rafael Rafailov, Archit Sharma, Eric Mitchell, et al. (Stanford University)",
    venue: "NeurIPS 2023",
    year: 2023,
    arxivId: "2305.18290",
    category: "Alignment & RL",
    summary: "Replaces complex Reinforcement Learning from Human Feedback (RLHF/PPO) loops by directly optimizing language models on preference pairs via a simple classification loss.",
    keyNovelty: "Closed-form substitution showing the optimal policy implicitly parameterizes the reward: $\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta; \\pi_{\\text{ref}}) = -\\mathbb{E}_{(x, y_w, y_l)}\\left[\\log \\sigma\\left(\\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)}\\right)\\right]$."
  },
  {
    id: "resnet",
    title: "Deep Residual Learning for Image Recognition",
    authors: "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research)",
    venue: "CVPR 2016 (Best Paper)",
    year: 2015,
    arxivId: "1512.03385",
    category: "Computer Vision & Multimodal",
    summary: "Introduces deep residual learning framework allowing networks up to 152 layers to train successfully without degradation via identity skip connections.",
    keyNovelty: "Residual reformulation $\\mathcal{H}(x) = \\mathcal{F}(x, \\{W_i\\}) + x$ enabling efficient backward gradient propagation through identity mappings."
  },
  {
    id: "sam-segment-anything",
    title: "Segment Anything",
    authors: "Alexander Kirillov, Eric Mintun, Nikhila Ravi, et al. (Meta AI)",
    venue: "ICCV 2023",
    year: 2023,
    arxivId: "2304.02643",
    category: "Computer Vision & Multimodal",
    summary: "A promptable segmentation model (SAM) trained on SA-1B (11M images, 1B masks) capable of zero-shot transfer to novel segmentation tasks in ~50ms.",
    keyNovelty: "Decoupled heavy ViT image encoder with lightweight prompt-guided transformer decoder operating in real-time on web/edge."
  }
];
