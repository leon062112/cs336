import math
import torch
from torch import Tensor
from jaxtyping import Float, Bool, Int


def linear(d_in, d_out, weights, in_features):
    assert weights.shape == (d_out, d_in)
    assert in_features.shape[-1] == d_in

    return in_features @ weights.transpose(-1, -2) 

def embedding(
    vocab_size,
    d_model,
    weights,
    token_ids,
):
    return weights[token_ids]

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

def swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Tensor,
    w2_weight: Tensor,
    w3_weight: Tensor,
    in_features: Tensor,
):
    # gate branch
    gate = in_features @ w1_weight.T
    # SiLU
    gate = silu(gate)
    # up branch
    up = in_features @ w3_weight.T
    # SwiGLU
    hidden = gate * up
    # down projection
    out = hidden @ w2_weight.T
    return out

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:

    d_k = Q.shape[-1]

    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    attn = torch.softmax(scores, dim=-1)

    output = torch.matmul(attn, V)
    return output

def multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Tensor,
    k_proj_weight: Tensor,
    v_proj_weight: Tensor,
    o_proj_weight: Tensor,
    in_features: Tensor,
) -> Tensor:
    """
    Args:
        in_features:
            (batch, seq_len, d_model)

    Returns:
        (batch, seq_len, d_model)
    """

    batch_size, seq_len, _ = in_features.shape
    d_k = d_model // num_heads
    # QKV projection
    Q = in_features @ q_proj_weight.T
    K = in_features @ k_proj_weight.T
    V = in_features @ v_proj_weight.T

    # split heads
    # (B,S,D) -> (B,H,S,d_k)
    Q = (Q.reshape(batch_size, seq_len, num_heads, d_k).transpose(1, 2))
    K = (K.reshape(batch_size, seq_len, num_heads, d_k).transpose(1, 2))
    V = (V.reshape(batch_size, seq_len, num_heads, d_k).transpose(1, 2))

    # mask
    mask = torch.tril(torch.ones(seq_len,seq_len,dtype=torch.bool,device=Q.device,))
    # SDPA
    attn_output = scaled_dot_product_attention(Q,K,V,mask)

    # merge heads
    # (B,H,S,d_k)-> (B,S,H,d_k) -> (B,S,D)
    attn_output = (attn_output.transpose(1, 2).reshape(batch_size, seq_len, d_model))
    
    # output projection
    output = attn_output @ o_proj_weight.T

    return output

def multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Tensor,
    k_proj_weight: Tensor,
    v_proj_weight: Tensor,
    o_proj_weight: Tensor,
    in_features: Tensor,
    token_positions: Tensor | None = None,
) -> Tensor:
    batch_size, seq_len, _ = in_features.shape
    d_k = d_model // num_heads

    assert d_model % num_heads == 0

    if token_positions is None:
        token_positions = torch.arange(seq_len, device=in_features.device)

    Q = in_features @ q_proj_weight.T
    K = in_features @ k_proj_weight.T
    V = in_features @ v_proj_weight.T

    # split heads
    # (B,S,D) -> (B,H,S,d_k)
    Q = (Q.reshape(batch_size, seq_len, num_heads, d_k).transpose(1, 2))
    K = (K.reshape(batch_size, seq_len, num_heads, d_k).transpose(1, 2))
    V = (V.reshape(batch_size, seq_len, num_heads, d_k).transpose(1, 2))

    # RoPE
    pos = token_positions
    while pos.ndim < Q.ndim - 1:
        pos = pos.unsqueeze(-2)
    Q = apply_rope(d_k, theta, max_seq_len, Q, pos)
    K = apply_rope(d_k, theta, max_seq_len, K, pos)

    # mask
    mask = torch.tril(torch.ones(seq_len,seq_len,dtype=torch.bool,device=Q.device,))
    # SDPA
    attn_output = scaled_dot_product_attention(Q,K,V,mask)

    # merge heads
    # (B,H,S,d_k)-> (B,S,H,d_k) -> (B,S,D)
    attn_output = (attn_output.transpose(1, 2).reshape(batch_size, seq_len, d_model))

    # output projection
    output = attn_output @ o_proj_weight.T

    return output


def apply_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, "... sequence_length d_k"],
    token_positions: Int[Tensor, "... sequence_length"],
) -> Float[Tensor, "... sequence_length d_k"]:

    assert in_query_or_key.shape[-1] == d_k
    assert d_k % 2 == 0
    device = in_query_or_key.device

    inv_freq = 1.0 / (
        theta ** (
            torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
            / d_k
        )
    )

    # (..., sequence_length, d_k/2)
    freqs = token_positions[..., None].float() * inv_freq

    cos = freqs.cos()
    sin = freqs.sin()

    x_even = in_query_or_key[..., 0::2]
    x_odd = in_query_or_key[..., 1::2]

    x_rot_even = x_even * cos - x_odd * sin
    x_rot_odd = x_even * sin + x_odd * cos

    out = torch.empty_like(in_query_or_key)
    out[..., 0::2] = x_rot_even
    out[..., 1::2] = x_rot_odd

    return out

def rmsnorm(
    d_model: int,
    eps: float,
    weights: Tensor,
    in_features: Tensor,
) -> Tensor:

    variance = in_features.pow(2).mean(dim=-1, keepdim=True)

    in_features = in_features * torch.rsqrt(
        variance + eps
    )

    return in_features * weights

def transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Tensor,
) -> Tensor:

    attn_input = rmsnorm(
        d_model=d_model,
        eps=1e-5,
        weights=weights["ln1.weight"],
        in_features=in_features,
    )

    attn_output = multihead_self_attention_with_rope(
        d_model=d_model,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        theta=theta,
        q_proj_weight=weights["attn.q_proj.weight"],
        k_proj_weight=weights["attn.k_proj.weight"],
        v_proj_weight=weights["attn.v_proj.weight"],
        o_proj_weight=weights["attn.output_proj.weight"],
        in_features=attn_input,
    )

    x = in_features + attn_output

    # FFN Block
    ffn_input = rmsnorm(
        d_model=d_model,
        eps=1e-5,
        weights=weights["ln2.weight"],
        in_features=x,
    )

    ffn_output = swiglu(
        d_model=d_model,
        d_ff=d_ff,
        w1_weight=weights["ffn.w1.weight"],
        w2_weight=weights["ffn.w2.weight"],
        w3_weight=weights["ffn.w3.weight"],
        in_features=ffn_input,
    )

    output = x + ffn_output

    return output

def transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Tensor,
) -> Tensor:

    x = embedding(vocab_size, d_model, weights["token_embeddings.weight"], in_indices)
    
    # Transformer Layers
    for layer_idx in range(num_layers):
        layer_weights = {
            "attn.q_proj.weight": weights[f"layers.{layer_idx}.attn.q_proj.weight"],
            "attn.k_proj.weight": weights[f"layers.{layer_idx}.attn.k_proj.weight"],
            "attn.v_proj.weight": weights[f"layers.{layer_idx}.attn.v_proj.weight"],
            "attn.output_proj.weight": weights[f"layers.{layer_idx}.attn.output_proj.weight"],
            "ln1.weight": weights[f"layers.{layer_idx}.ln1.weight"],
            "ffn.w1.weight": weights[f"layers.{layer_idx}.ffn.w1.weight"],
            "ffn.w2.weight": weights[f"layers.{layer_idx}.ffn.w2.weight"],
            "ffn.w3.weight": weights[f"layers.{layer_idx}.ffn.w3.weight"],
            "ln2.weight": weights[f"layers.{layer_idx}.ln2.weight"],
        }

        x = transformer_block(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_len=context_length,
            theta=rope_theta,
            weights=layer_weights,
            in_features=x,
        )

    # Final RMSNorm
    x = rmsnorm( d_model=d_model, eps=1e-5, weights=weights["ln_final.weight"],in_features=x)

    # LM Head
    logits = x @ weights["lm_head.weight"].T

    return logits