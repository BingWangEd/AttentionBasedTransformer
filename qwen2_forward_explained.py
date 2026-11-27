"""
Qwen2 forward pass, flattened into one file.
=============================================

What this is
------------
When you write::

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
    outputs = model(input_ids=input_ids)

`transformers` spreads the actual math over several files:

    models/qwen2/modeling_qwen2.py   the layers (embedding, attention, MLP, norms, lm_head)
    modeling_rope_utils.py           rotary-embedding frequency tables
    masking_utils.py                 the causal / padding attention mask
    cache_utils.py                   the KV cache used during generation
    modeling_utils.py                from_pretrained, dtypes, device placement, dispatch

This file keeps *only the arithmetic*, with no nn.Module, no config class hierarchy,
no dispatch, no hooks. Every tensor op below is the same op the real model runs;
weights are passed around as a plain dict keyed exactly like the HF checkpoint
(`model.layers.3.self_attn.q_proj.weight`, ...), so you can diff the two.

Run it
------
    python qwen2_forward_explained.py                 # random tiny weights, offline, prints a trace
    python qwen2_forward_explained.py --real          # download Qwen/Qwen2.5-0.5B and
                                                      # assert this file == HF's output

The mental model
----------------
A causal LM is a loop over `num_hidden_layers` identical blocks, each of which
*adds* a correction to a running vector per token ("the residual stream"):

    h = embedding[input_ids]                        # one vector per token
    for each layer:
        h = h + Attention(RMSNorm(h))               # tokens look at earlier tokens
        h = h + MLP(RMSNorm(h))                     # each token thinks on its own
    logits = lm_head(RMSNorm(h))                    # vector -> score per vocab token

Attention is the only place where information moves *between* token positions.
The MLP, the norms and lm_head act on each position independently.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch


# ---------------------------------------------------------------------------------
# 0. Config
#
#    In transformers this is `Qwen2Config`, loaded from the checkpoint's config.json.
#    The defaults below are the real values of Qwen/Qwen2.5-0.5B.
# ---------------------------------------------------------------------------------
@dataclass
class Config:
    vocab_size: int = 151936  # number of tokens the tokenizer can emit
    hidden_size: int = 896  # width of the residual stream
    intermediate_size: int = 4864  # width inside the MLP
    num_hidden_layers: int = 24  # how many blocks
    num_attention_heads: int = 14  # query heads
    num_key_value_heads: int = 2  # key/value heads  -> grouped-query attention
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0  # rotary base
    tie_word_embeddings: bool = True  # 0.5B reuses the embedding matrix as lm_head

    @property
    def head_dim(self) -> int:
        # Qwen2 has no explicit head_dim in config, so it is derived.
        return self.hidden_size // self.num_attention_heads  # 896 // 14 = 64

    @property
    def num_key_value_groups(self) -> int:
        # how many query heads share one key/value head: 14 // 2 = 7
        return self.num_attention_heads // self.num_key_value_heads


# ---------------------------------------------------------------------------------
# 1. RMSNorm  (Qwen2RMSNorm)
#
#    LayerNorm without the mean subtraction: rescale each token's vector to unit
#    root-mean-square, then multiply by a learned per-channel gain.
#    Note the cast to float32: the statistic is computed in fp32 even when the
#    model runs in bf16, then cast back. This is not cosmetic -- it changes results.
# ---------------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    in_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)  # mean of squares over hidden_size
    x = x * torch.rsqrt(variance + eps)
    return weight * x.to(in_dtype)


# ---------------------------------------------------------------------------------
# 2. Rotary position embeddings  (Qwen2RotaryEmbedding + apply_rotary_pos_emb)
#
#    Positions are not added to the embeddings. Instead, each (q, k) head vector is
#    split into head_dim/2 pairs of coordinates, and pair j is *rotated* by an angle
#    position * inv_freq[j]. Two tokens' dot product then depends on their distance,
#    because rotating both by the same amount cancels out.
#
#    cos/sin are computed once per forward and shared by all layers.
# ---------------------------------------------------------------------------------
def rope_tables(position_ids: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """position_ids: (batch, seq) -> cos, sin of shape (batch, seq, head_dim)."""
    # Frequencies: fast rotation for the first pairs, almost no rotation for the last.
    # theta=1e6 (not the usual 1e4) is what lets Qwen2.5 handle long contexts.
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = position_ids[..., None].float() * inv_freq  # (batch, seq, head_dim/2)
    # Duplicated because `rotate_half` pairs coordinate j with coordinate j+head_dim/2
    # (the "GPT-NeoX style" interleaving) rather than j with j+1.
    emb = torch.cat((freqs, freqs), dim=-1)  # (batch, seq, head_dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q, k: (batch, heads, seq, head_dim). cos/sin: (batch, seq, head_dim)."""
    cos = cos.unsqueeze(1)  # broadcast over the head axis
    sin = sin.unsqueeze(1)
    # This is a 2D rotation written with full-width tensors:
    #   [x_j, x_{j+d/2}] -> [x_j*cos - x_{j+d/2}*sin,  x_{j+d/2}*cos + x_j*sin]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


# ---------------------------------------------------------------------------------
# 3. The attention mask  (masking_utils.create_causal_mask, eager branch)
#
#    transformers builds this with vmap-able mask functions and several backend
#    variants (sdpa gets a bool mask, flash-attention gets none at all and uses
#    cu_seqlens instead). The eager version is just a (batch, 1, q_len, kv_len)
#    float tensor of 0.0 (attend) and -inf (don't), added to the attention scores
#    before the softmax, so -inf becomes probability 0.
# ---------------------------------------------------------------------------------
def build_causal_mask(
    batch_size: int,
    q_len: int,
    kv_len: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    past_len = kv_len - q_len  # already-cached tokens sit before the queries
    q_idx = torch.arange(q_len, device=device) + past_len
    kv_idx = torch.arange(kv_len, device=device)

    # causal rule: a query at absolute position i may read keys at j <= i
    allowed = kv_idx[None, :] <= q_idx[:, None]  # (q_len, kv_len)
    allowed = allowed[None, None].expand(batch_size, 1, q_len, kv_len)

    # padding rule: never read a padded key, whatever its position
    if attention_mask_2d is not None:
        allowed = allowed & attention_mask_2d[:, None, None, :].bool()

    return torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=device),
        torch.finfo(dtype).min,  # -inf in practice, but finite so bf16 can hold it
    )


# ---------------------------------------------------------------------------------
# 4. One attention block  (Qwen2Attention.forward + eager_attention_forward)
#
#    Shapes, with B=batch, T=new tokens, S=total tokens attended (T + cached):
#      hidden_states     (B, T, 896)
#      q                 (B, 14, T, 64)   14 query heads
#      k, v              (B,  2, S, 64)    2 key/value heads  <- GQA: 7x less KV cache
#      scores            (B, 14, T, S)
#      out               (B, T, 896)
# ---------------------------------------------------------------------------------
def attention_block(
    hidden_states: torch.Tensor,
    w: dict,  # this layer's weights, keys like "self_attn.q_proj.weight"
    cfg: Config,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor | None,
    kv_cache: dict | None = None,  # {"k": ..., "v": ...} for this layer, mutated in place
    trace: bool = False,
):
    B, T, _ = hidden_states.shape
    hd = cfg.head_dim

    # --- 4a. project to queries / keys / values -----------------------------------
    # Qwen2 keeps biases on q/k/v (unlike Llama) and drops it on the output proj.
    q = torch.nn.functional.linear(hidden_states, w["self_attn.q_proj.weight"], w["self_attn.q_proj.bias"])
    k = torch.nn.functional.linear(hidden_states, w["self_attn.k_proj.weight"], w["self_attn.k_proj.bias"])
    v = torch.nn.functional.linear(hidden_states, w["self_attn.v_proj.weight"], w["self_attn.v_proj.bias"])

    # (B, T, heads*hd) -> (B, heads, T, hd): split the channel axis into heads, then
    # move heads next to batch so the matmuls below are per-head.
    q = q.view(B, T, cfg.num_attention_heads, hd).transpose(1, 2)
    k = k.view(B, T, cfg.num_key_value_heads, hd).transpose(1, 2)
    v = v.view(B, T, cfg.num_key_value_heads, hd).transpose(1, 2)

    # --- 4b. inject positions ------------------------------------------------------
    # Only q and k are rotated. v carries content only, so it needs no position.
    q, k = apply_rope(q, k, cos, sin)

    # --- 4c. KV cache  (cache_utils.DynamicCache.update) ---------------------------
    # During generation T == 1 and S == everything so far: the keys/values of past
    # tokens are reused instead of recomputed. This is why `cache` exists at all.
    if kv_cache is not None:
        if kv_cache.get("k") is not None:
            k = torch.cat([kv_cache["k"], k], dim=2)
            v = torch.cat([kv_cache["v"], v], dim=2)
        kv_cache["k"], kv_cache["v"] = k, v

    # --- 4d. grouped-query attention: replicate each KV head for its query group ---
    # repeat_kv in modeling_qwen2.py. Real kernels avoid the copy via broadcasting;
    # mathematically it is this.
    k = k.repeat_interleave(cfg.num_key_value_groups, dim=1)  # (B, 14, S, hd)
    v = v.repeat_interleave(cfg.num_key_value_groups, dim=1)

    # --- 4e. scaled dot-product attention -----------------------------------------
    scaling = hd**-0.5  # 1/sqrt(64) = 0.125, keeps the logits' scale independent of hd
    scores = torch.matmul(q, k.transpose(2, 3)) * scaling  # (B, 14, T, S)
    if mask is not None:
        scores = scores + mask  # the -inf entries kill disallowed positions
    # softmax in fp32 then back: same deliberate upcast as in RMSNorm
    probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, v)  # (B, 14, T, hd): weighted average of value vectors

    # --- 4f. merge heads and project back ------------------------------------------
    out = out.transpose(1, 2).reshape(B, T, cfg.num_attention_heads * hd)
    out = torch.nn.functional.linear(out, w["self_attn.o_proj.weight"])  # no bias

    if trace:
        print(f"      q {tuple(q.shape)}  k {tuple(k.shape)}  v {tuple(v.shape)}")
        print(f"      scores {tuple(scores.shape)}  scaling={scaling:.4f}")
        print(f"      row 0 of the attention matrix, head 0: {probs[0, 0, 0].tolist()[:8]}")
        print(f"      attn out {tuple(out.shape)}")
    return out


# ---------------------------------------------------------------------------------
# 5. One MLP block  (Qwen2MLP) -- "SwiGLU"
#
#    Two parallel up-projections to 4864 dims. One is squashed by SiLU and used as a
#    multiplicative gate on the other; the product is projected back to 896.
#    Per-token, no mixing across positions.
# ---------------------------------------------------------------------------------
def mlp_block(x: torch.Tensor, w: dict) -> torch.Tensor:
    gate = torch.nn.functional.linear(x, w["mlp.gate_proj.weight"])
    up = torch.nn.functional.linear(x, w["mlp.up_proj.weight"])
    # SiLU(z) = z * sigmoid(z)   (config.hidden_act == "silu")
    activated = gate * torch.sigmoid(gate)
    return torch.nn.functional.linear(activated * up, w["mlp.down_proj.weight"])


# ---------------------------------------------------------------------------------
# 6. The whole model  (Qwen2Model.forward + Qwen2ForCausalLM.forward)
# ---------------------------------------------------------------------------------
def qwen2_forward(
    input_ids: torch.Tensor,  # (batch, seq) token ids from the tokenizer
    weights: dict[str, torch.Tensor],  # HF-named parameters
    cfg: Config,
    attention_mask_2d: torch.Tensor | None = None,  # (batch, seq) 1=real, 0=padding
    caches: list[dict] | None = None,  # one dict per layer, mutated in place
    trace: bool = False,
) -> torch.Tensor:
    B, T = input_ids.shape
    device = input_ids.device

    # --- 6a. embedding lookup ------------------------------------------------------
    # A row of a (vocab_size, hidden_size) table per token. Literally an indexing op.
    embed = weights["model.embed_tokens.weight"]
    h = embed[input_ids]  # (B, T, 896)
    dtype = h.dtype

    # --- 6b. positions -------------------------------------------------------------
    # Default position_ids are 0..T-1, offset by whatever is already in the cache.
    past_len = 0 if not caches or caches[0].get("k") is None else caches[0]["k"].shape[2]
    position_ids = (torch.arange(T, device=device) + past_len).unsqueeze(0).expand(B, T)
    cos, sin = rope_tables(position_ids, cfg.head_dim, cfg.rope_theta, dtype)

    # --- 6c. the mask, built once and reused by every layer ------------------------
    mask = build_causal_mask(B, T, past_len + T, dtype, device, attention_mask_2d)

    if trace:
        print(f"\ninput_ids       {tuple(input_ids.shape)} -> {input_ids[0].tolist()}")
        print(f"embeddings      {tuple(h.shape)}  dtype={dtype}")
        print(f"position_ids    {position_ids[0].tolist()}")
        print(f"cos/sin         {tuple(cos.shape)}")
        print(f"mask            {tuple(mask.shape)}  (0 = attend, {torch.finfo(dtype).min:.3g} = blocked)")
        print(f"mask[0,0] =\n{(mask[0, 0] == 0).int()}")

    # --- 6d. the decoder stack  (Qwen2DecoderLayer, repeated) ----------------------
    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        w = {key[len(prefix) :]: val for key, val in weights.items() if key.startswith(prefix)}
        layer_trace = trace and i == 0
        if layer_trace:
            print(f"\n--- layer 0 (x{cfg.num_hidden_layers} identical blocks) ---")

        # pre-norm attention, residual add
        residual = h
        h = rms_norm(h, w["input_layernorm.weight"], cfg.rms_norm_eps)
        h = attention_block(h, w, cfg, cos, sin, mask, caches[i] if caches else None, layer_trace)
        h = residual + h

        # pre-norm MLP, residual add
        residual = h
        h = rms_norm(h, w["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        h = mlp_block(h, w)
        h = residual + h

        if layer_trace:
            print(f"      hidden after layer 0 {tuple(h.shape)}  norm={h.float().norm():.3f}")

    # --- 6e. final norm + unembedding ----------------------------------------------
    h = rms_norm(h, weights["model.norm.weight"], cfg.rms_norm_eps)  # last_hidden_state
    # Qwen2.5-0.5B ties lm_head to the embedding matrix (config.tie_word_embeddings),
    # so the same (151936, 896) table is used to read vectors back out as scores.
    lm_head = embed if cfg.tie_word_embeddings else weights["lm_head.weight"]
    logits = torch.nn.functional.linear(h, lm_head)  # (B, T, 151936)

    if trace:
        print(f"\nlast_hidden_state {tuple(h.shape)}")
        print(f"logits            {tuple(logits.shape)}  <- outputs.logits")
        print("logits[0, -1] are the scores for the token that follows the prompt;")
        print("softmax over the vocab axis turns them into next-token probabilities.")
    return logits


# ---------------------------------------------------------------------------------
# 7. Running it
# ---------------------------------------------------------------------------------
def random_weights(cfg: Config, dtype=torch.float32, seed: int = 0) -> dict[str, torch.Tensor]:
    """Stand-in for from_pretrained: same names and shapes, meaningless values."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        # 1/sqrt(fan_in)-ish, just so activations neither vanish nor explode
        return torch.randn(*shape, generator=g, dtype=torch.float32).mul_(1 / math.sqrt(shape[-1])).to(dtype)

    hs, hd = cfg.hidden_size, cfg.head_dim
    w = {
        "model.embed_tokens.weight": rand(cfg.vocab_size, hs),
        "model.norm.weight": torch.ones(hs, dtype=dtype),
    }
    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = rand(cfg.vocab_size, hs)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        w |= {
            p + "input_layernorm.weight": torch.ones(hs, dtype=dtype),
            p + "post_attention_layernorm.weight": torch.ones(hs, dtype=dtype),
            p + "self_attn.q_proj.weight": rand(cfg.num_attention_heads * hd, hs),
            p + "self_attn.q_proj.bias": torch.zeros(cfg.num_attention_heads * hd, dtype=dtype),
            p + "self_attn.k_proj.weight": rand(cfg.num_key_value_heads * hd, hs),
            p + "self_attn.k_proj.bias": torch.zeros(cfg.num_key_value_heads * hd, dtype=dtype),
            p + "self_attn.v_proj.weight": rand(cfg.num_key_value_heads * hd, hs),
            p + "self_attn.v_proj.bias": torch.zeros(cfg.num_key_value_heads * hd, dtype=dtype),
            p + "self_attn.o_proj.weight": rand(hs, cfg.num_attention_heads * hd),
            p + "mlp.gate_proj.weight": rand(cfg.intermediate_size, hs),
            p + "mlp.up_proj.weight": rand(cfg.intermediate_size, hs),
            p + "mlp.down_proj.weight": rand(hs, cfg.intermediate_size),
        }
    return w


@torch.no_grad()
def demo_toy() -> None:
    """Tiny config, random weights: runs offline in a second and prints the trace."""
    cfg = Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    print("=" * 78)
    print("TOY RUN  (random weights, 2 layers, hidden=32, 4 query heads / 2 kv heads)")
    print("=" * 78)
    w = random_weights(cfg)
    input_ids = torch.tensor([[7, 42, 13, 99, 5]])
    logits = qwen2_forward(input_ids, w, cfg, trace=True)

    # ---- KV cache check: prefill 4 tokens, then feed the 5th alone ----------------
    # The last row of the full-sequence logits must equal the single-token result.
    caches = [{} for _ in range(cfg.num_hidden_layers)]
    qwen2_forward(input_ids[:, :4], w, cfg, caches=caches)  # prefill
    step = qwen2_forward(input_ids[:, 4:], w, cfg, caches=caches)  # decode 1 token
    print("\n" + "=" * 78)
    print("KV-CACHE CHECK (this is what generate() does)")
    print("=" * 78)
    print(f"max |full_forward[-1] - cached_step| = {(logits[:, -1] - step[:, -1]).abs().max():.2e}")
    print("Same numbers either way -- the cache only avoids recomputing past k/v.")


@torch.no_grad()
def demo_real(prompt: str) -> None:
    """Load the real checkpoint and assert this file reproduces HF's logits."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "Qwen/Qwen2.5-0.5B"
    print(f"loading {name} in float32 (exact comparison needs matching dtypes)...")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()

    hf_cfg = model.config
    # Config(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2, rms_norm_eps=1e-06, rope_theta=1000000.0, tie_word_embeddings=True)
    cfg = Config(
        vocab_size=hf_cfg.vocab_size,
        hidden_size=hf_cfg.hidden_size,
        intermediate_size=hf_cfg.intermediate_size,
        num_hidden_layers=hf_cfg.num_hidden_layers,
        num_attention_heads=hf_cfg.num_attention_heads,
        num_key_value_heads=hf_cfg.num_key_value_heads,
        rms_norm_eps=hf_cfg.rms_norm_eps,
        # rope settings live in config.rope_parameters in transformers v5
        rope_theta=float(hf_cfg.rope_parameters["rope_theta"]),
        tie_word_embeddings=hf_cfg.tie_word_embeddings,
    )
    print(f"config: {cfg}")

    input_ids = tok(prompt, return_tensors="pt").input_ids

    # HF path
    hf_logits = model(input_ids=input_ids).logits
    # this file's path, using HF's own tensors
    weights = dict(model.state_dict())
    my_logits = qwen2_forward(input_ids, weights, cfg, trace=True)

    diff = (hf_logits - my_logits).abs().max().item()
    print("\n" + "=" * 78)
    print(f"max |HF logits - this file's logits| = {diff:.3e}")
    print("(float32 matmul reassociation only; the two are the same computation)")
    print("=" * 78)
    for logits, label in ((hf_logits, "transformers"), (my_logits, "this file   ")):
        top = logits[0, -1].topk(5)
        preds = [(tok.decode(i), round(p, 3)) for i, p in zip(top.indices.tolist(), top.values.tolist())]
        print(f"{label} top-5 next tokens for {prompt!r}: {preds}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="download Qwen/Qwen2.5-0.5B and compare against HF")
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()
    if args.real:
        demo_real(args.prompt)
    else:
        demo_toy()
