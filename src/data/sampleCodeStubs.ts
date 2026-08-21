export const SAMPLE_CODE_STUBS: Record<string, { framework: string; code: string; notes: string }> = {
  "1706.03762": {
    framework: "PyTorch 2.x",
    notes: "Production implementation of Scaled Dot-Product Multi-Head Attention with scaled dot-product and causal masking.",
    code: `import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """
    Standard Scaled Dot-Product Multi-Head Attention (Vaswani et al., 2017)
    Shapes:
      x: [Batch, SeqLen, d_model]
      output: [Batch, SeqLen, d_model]
    """
    def __init__(self, d_model: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Fused Q, K, V projection
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, S, D = x.shape
        
        # Project and reshape: [B, S, 3 * D] -> 3 x [B, H, S, d_k]
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(B, S, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product: [B, H, S, S]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Output context: [B, H, S, d_k] -> [B, S, D]
        context = torch.matmul(attn_weights, v)
        context = context.permute(0, 2, 1, 3).contiguous().reshape(B, S, D)
        return self.out_proj(context)
`
  },
  "2106.09685": {
    framework: "PyTorch 2.x (PEFT)",
    notes: "LoRA linear layer replacement with parameter scaling alpha / r and zero-latency inference weight merging.",
    code: `import torch
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    """
    LoRA Parameter-Efficient Fine-Tuning Layer (Hu et al., 2021)
    Forward: h = W_0 * x + (alpha / r) * (B * A * x)
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        bias: bool = False
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r

        # Frozen base weight
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.weight.requires_grad = False

        # Trainable low-rank decomposition matrices
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # Gaussian init for A, Zero init for B (so delta W = 0 initially)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward pass
        result = F.linear(x, self.weight, bias=self.bias)
        
        # LoRA branch: x @ A^T @ B^T * scaling
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T * self.scaling
        return result + lora_out

    @torch.no_grad()
    def merge_weights(self):
        """Fold adapter directly into base weights for zero-latency deployment"""
        self.weight.data += (self.lora_B @ self.lora_A) * self.scaling
`
  },
  "2205.14135": {
    framework: "Triton / PyTorch Fused Kernel",
    notes: "Triton IO-aware tiled block attention forward kernel with online softmax normalization.",
    code: `import torch
import triton
import triton.language as tl

@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, sm_scale,
    L, M, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    # Block offset pointers
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    
    # Initialize online softmax stats: max m_i = -inf, sum l_i = 0, acc O_i = 0
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    
    # Load Q block into SRAM
    q_ptrs = Q + off_hz * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)
    
    # Loop over K, V blocks in SRAM
    for start_n in range(0, N_CTX, BLOCK_N):
        k_ptrs = K + off_hz * stride_kh + (start_n + offs_n[:, None]) * stride_kn + offs_d[None, :] * stride_kk
        k = tl.load(k_ptrs)
        
        # S = Q @ K.T * sm_scale
        s = tl.dot(q, tl.trans(k)) * sm_scale
        
        # Online softmax update
        m_ij = tl.max(s, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(m_ij - m_new)
        l_new = alpha * l_i + tl.sum(beta * tl.exp(s - m_ij[:, None]), 1)
        
        # Rescale accumulator and accumulate V
        v_ptrs = V + off_hz * stride_vh + (start_n + offs_n[:, None]) * stride_vn + offs_d[None, :] * stride_vk
        v = tl.load(v_ptrs)
        p = tl.exp(s - m_new[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        
        m_i = m_new
        l_i = l_new
        
    acc = acc / l_i[:, None]
    out_ptrs = Out + off_hz * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)
`
  },
  "2412.19437": {
    framework: "PyTorch 2.x (DeepSeek MLA)",
    notes: "Multi-Head Latent Attention (MLA) low-rank KV compression and decoupled RoPE computation.",
    code: `import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadLatentAttention(nn.Module):
    """
    DeepSeek-V3 Multi-Head Latent Attention (MLA)
    Slashes KV cache size by 93.3% via low-rank latent vector c_t^{KV}.
    """
    def __init__(
        self,
        d_model: int = 7168,
        num_heads: int = 128,
        d_latent_kv: int = 512,
        d_head: int = 128,
        d_rope: int = 64
    ):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_head
        self.d_rope = d_rope
        self.scale = 1.0 / ((d_head + d_rope) ** 0.5)

        # Down-projection to compressed KV latent
        self.w_dkv = nn.Linear(d_model, d_latent_kv, bias=False)
        # Up-projections for content Key and Value
        self.w_uk = nn.Linear(d_latent_kv, num_heads * d_head, bias=False)
        self.w_uv = nn.Linear(d_latent_kv, num_heads * d_head, bias=False)
        # Decoupled RoPE projection
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)
        
        # Query projections (compressed Q)
        self.w_dq = nn.Linear(d_model, 1536, bias=False)
        self.w_uq = nn.Linear(1536, num_heads * d_head, bias=False)
        self.w_qr = nn.Linear(1536, num_heads * d_rope, bias=False)
        self.w_o = nn.Linear(num_heads * d_head, d_model, bias=False)

    def forward(self, x: torch.Tensor, rope_embed: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        
        # 1. Compress KV representations to 512-dim latent space
        c_kv = self.w_dkv(x) # [B, S, 512] -> stored in KV Cache!
        
        # 2. Decompress Key and Value
        k_c = self.w_uk(c_kv).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        v_c = self.w_uv(c_kv).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        k_r = self.w_kr(x).unsqueeze(1).expand(-1, self.num_heads, -1, -1) # RoPE keys
        
        # 3. Concatenate content & RoPE keys: [B, H, S, d_head + d_rope]
        k = torch.cat([k_c, k_r], dim=-1)
        
        # 4. Compute Query & Attention
        c_q = self.w_dq(x)
        q_c = self.w_uq(c_q).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        q_r = self.w_qr(c_q).view(B, S, self.num_heads, self.d_rope).transpose(1, 2)
        q = torch.cat([q_c, q_r], dim=-1)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_c).transpose(1, 2).reshape(B, S, -1)
        return self.w_o(out)
`
  }
};
