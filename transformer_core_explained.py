"""
The three things that matter: layer flow, attention, FFN.
=========================================================

A stripped-down companion to `qwen2_forward_explained.py`. Same architecture,
but everything that isn't one of your three questions has been deleted:

    deleted   RMSNorm            (real models normalize before each sublayer)
    deleted   rotary embeddings  (real models rotate q/k to encode position)
    deleted   the batch axis     (one sequence only, so every tensor is 2D)
    deleted   grouped-query attn (here every query head has its own k/v head)
    deleted   the KV cache, dtypes, weight loading, dispatch

What's left is 5 tokens, 8 channels, 2 heads, 2 layers -- small enough that every
number is printed and you can follow the arithmetic by eye. Weights are random,
so the *values* are meaningless; the *shapes and the flow* are exactly a real
decoder's.

Run:  python transformer_core_explained.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)

# A toy "sentence" -- the same prompt the real-model scripts use, so the two
# decks read as one example. Think of these as already-tokenized words.
TOKENS = ["The", "capital", "of", "France", "is"]
VOCAB = ["The", "capital", "of", "France", "is", "Paris", "."]

D_MODEL = 8  # width of the residual stream; hidden size of each token vector   (Qwen2.5-0.5B: 896)
N_HEADS = 2  # attention heads                (Qwen2.5-0.5B: 14)
HEAD_DIM = 4  # D_MODEL // N_HEADS            (Qwen2.5-0.5B: 64)
D_FF = 16  # width inside the FFN             (Qwen2.5-0.5B: 4864)
N_LAYERS = 2  # number of blocks              (Qwen2.5-0.5B: 24)


# =================================================================================
# PART 0 -- the weights
#
# One block has 6 matrices. That's the entire parameter budget of a transformer
# layer (plus norms, which we dropped). Note the shape convention here is
# (in_features, out_features) and we write `x @ W`; PyTorch's nn.Linear stores the
# transpose and computes `x @ W.T`. Same math, fewer `.T`s to read.
# =================================================================================
@dataclass
class Block:
    W_q: torch.Tensor  # (D_MODEL, N_HEADS*HEAD_DIM)  "what am I looking for?"
    W_k: torch.Tensor  # (D_MODEL, N_HEADS*HEAD_DIM)  "what do I offer?"
    W_v: torch.Tensor  # (D_MODEL, N_HEADS*HEAD_DIM)  "what do I pass on?"
    W_o: torch.Tensor  # (N_HEADS*HEAD_DIM, D_MODEL)  merge heads back
    W_in: torch.Tensor  # (D_MODEL, D_FF)             FFN: widen
    W_out: torch.Tensor  # (D_FF, D_MODEL)            FFN: narrow


def random_block(gen) -> Block:
    def rnd(a, b):
        return torch.randn(a, b, generator=gen) * (1 / math.sqrt(a))

    return Block(
        W_q=rnd(D_MODEL, N_HEADS * HEAD_DIM),
        W_k=rnd(D_MODEL, N_HEADS * HEAD_DIM),
        W_v=rnd(D_MODEL, N_HEADS * HEAD_DIM),
        W_o=rnd(N_HEADS * HEAD_DIM, D_MODEL),
        W_in=rnd(D_MODEL, D_FF),
        W_out=rnd(D_FF, D_MODEL),
    )


# =================================================================================
# PART 1 -- ATTENTION: Q, K, V
#
# Input  x: (T, D_MODEL)   -- one vector per token
# Output  : (T, D_MODEL)   -- same shape, but each row now contains information
#                             pulled from *other* rows
#
# The idea in one sentence: every token emits a query, every token advertises a
# key, the query-key dot product says how relevant that token is, and the result
# is a weighted average of the other tokens' values.
#
#   q_i . k_j  large  ->  token i cares a lot about token j  ->  token i's output
#                         absorbs a lot of v_j
#
# Three asymmetries worth internalising:
#   * q and k are different projections, so relevance is directional:
#     "cat" attending to "the" is not the same score as "the" attending to "cat".
#   * v is separate from k: *how findable* a token is (k) is decoupled from
#     *what it contributes once found* (v).
#   * the causal mask zeroes the upper triangle, so token i never sees token j > i.
# =================================================================================
def attention(x: torch.Tensor, b: Block, trace: bool = False) -> torch.Tensor:
    T = x.shape[0]

    # --- 1a. one linear projection each -------------------------------------------
    # Same input, three different "views" of it.
    q = x @ b.W_q  # (T, N_HEADS*HEAD_DIM)
    k = x @ b.W_k
    v = x @ b.W_v

    # --- 1b. split into heads ------------------------------------------------------
    # The 
    #  axis is chopped into N_HEADS independent slices. Each head runs
    # the whole attention computation on its own 4 channels and they never talk
    # until step 1f. That's what lets one head track syntax while another tracks,
    # say, subject-verb agreement.
    q = q.view(T, N_HEADS, HEAD_DIM).transpose(0, 1)  # (N_HEADS, T, HEAD_DIM)
    k = k.view(T, N_HEADS, HEAD_DIM).transpose(0, 1)
    v = v.view(T, N_HEADS, HEAD_DIM).transpose(0, 1)

    # --- 1c. every query dotted with every key -------------------------------------
    # scores[h, i, j] = q[h, i] . k[h, j] / sqrt(HEAD_DIM)
    # The division keeps the numbers in a range where softmax isn't saturated;
    # without it, larger HEAD_DIM would mechanically produce sharper attention.
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(HEAD_DIM)  # (N_HEADS, T, T)

    # --- 1d. causal mask -----------------------------------------------------------
    # A language model predicts token i+1 from tokens <= i, so position i must not
    # read the future. -inf before the softmax becomes exactly 0 probability after.
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal, float("-inf"))

    # --- 1e. softmax over the key axis ---------------------------------------------
    # Each row becomes a probability distribution over "which earlier tokens do I
    # read". Rows sum to 1 -- attention *redistributes* information, it doesn't
    # amplify it.
    weights = torch.softmax(scores, dim=-1)  # (N_HEADS, T, T)

    # --- 1f. weighted average of the values, then merge heads ----------------------
    out = weights @ v  # (N_HEADS, T, HEAD_DIM)
    out = out.transpose(0, 1).reshape(T, N_HEADS * HEAD_DIM)  # concat the heads
    out = out @ b.W_o  # let the heads mix, and return to D_MODEL

    if trace:
        print(f"    x {tuple(x.shape)} -> q,k,v {tuple(q.shape)} each (heads, tokens, head_dim)")
        for h in range(N_HEADS):
            show_matrix(weights[h], f"    attention weights, head {h}  (row = who is asking)")
        print(f"    output {tuple(out.shape)}")
    return out


def attention_one_head_by_hand(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The same thing as 1c-1f for a single head, with explicit loops and no matmul.

    Read this if the batched version hides what's happening. q, k, v: (T, HEAD_DIM).
    """
    T, head_dim = q.shape
    out = torch.zeros(T, head_dim)
    for i in range(T):  # for each token that is "asking"
        # only keys 0..i -- this loop bound *is* the causal mask
        raw = [float(torch.dot(q[i], k[j])) / math.sqrt(head_dim) for j in range(i + 1)]
        biggest = max(raw)  # subtract the max: standard softmax overflow guard
        exps = [math.exp(s - biggest) for s in raw]
        total = sum(exps)
        for j in range(i + 1):
            out[i] += (exps[j] / total) * v[j]  # accumulate a weighted average of values
    return out


# =================================================================================
# PART 2 -- THE FFN (a.k.a. MLP)
#
# Input  x: (T, D_MODEL) -> Output: (T, D_MODEL)
#
# Two matrices with a nonlinearity between them. Widen 8 -> 16, bend, narrow back.
# The only thing to really understand: **there is no token axis in this function.**
# Row i of the output depends on row i of the input and nothing else. Attention
# moves information between positions; the FFN is where each position does its
# private processing of whatever it just collected.
#
# The widening matters: D_FF is ~4-5x D_MODEL in real models, and roughly 2/3 of a
# transformer's parameters live here. The usual reading is that the first matrix
# detects features ("is this token a plural noun in a prepositional phrase?") and
# the second writes conclusions back into the residual stream.
# =================================================================================
def ffn(x: torch.Tensor, b: Block, trace: bool = False) -> torch.Tensor:
    hidden = x @ b.W_in  # (T, D_FF)      widen
    hidden = torch.relu(hidden)  # (T, D_FF)      bend: without this the two
    #                                              matmuls would collapse into one
    out = hidden @ b.W_out  # (T, D_MODEL)   narrow
    if trace:
        print(f"    {tuple(x.shape)} -> widen {tuple(hidden.shape)} -> relu -> narrow {tuple(out.shape)}")
        dead = (hidden == 0).sum().item()
        print(f"    relu zeroed {dead}/{hidden.numel()} units -- each token activates a different subset")
    return out


def ffn_swiglu(x: torch.Tensor, W_gate, W_up, W_down) -> torch.Tensor:
    """What Qwen2/Llama actually use, for reference. Same shape in, same shape out.

    Three matrices instead of two: one branch is squashed and multiplies the other,
    so the nonlinearity is a learned per-channel gate rather than a fixed bend.
    Still strictly per-token. If PART 2 makes sense, this is a detail.
    """
    gate = x @ W_gate
    return ((gate * torch.sigmoid(gate)) * (x @ W_up)) @ W_down


# =================================================================================
# PART 3 -- THE STACK: how information flows through layers
#
# The thing that took me longest to see: a transformer is not a pipeline where
# layer n+1 consumes layer n's output and discards the input. It's a single vector
# per token -- the "residual stream" -- that every sublayer *reads from and adds
# back into*:
#
#     h = h + attention(h)      <- the only cross-token step
#     h = h + ffn(h)            <- per-token processing
#
# Consequences:
#   * h always has shape (T, D_MODEL). It never changes size, which is why you can
#     stack 2 layers or 80 with no code change.
#   * Gradients reach layer 0 directly through the `+`, so depth doesn't kill
#     training.
#   * Sublayers *edit* a representation rather than rebuild it. Early layers tend
#     to write local/syntactic information, later layers overwrite and refine it.
#   * Real models put a norm on the branch (`h = h + attn(norm(h))`) to keep the
#     stream's magnitude in check. We dropped it; watch the norms below grow.
# =================================================================================
def run_stack(h: torch.Tensor, blocks: list[Block], trace: bool = False) -> torch.Tensor:
    for i, b in enumerate(blocks):
        if trace:
            print(f"\n  ----- layer {i} -----")
            print(f"  residual stream in: {tuple(h.shape)}, magnitude {h.norm():.2f}")
            print("  [attention]")
        delta = attention(h, b, trace)
        h = h + delta  # <-- residual add
        if trace:
            print(f"    attention contributed magnitude {delta.norm():.2f} -> stream now {h.norm():.2f}")
            print("  [ffn]")
        delta = ffn(h, b, trace)
        h = h + delta  # <-- residual add
        if trace:
            print(f"    ffn contributed magnitude {delta.norm():.2f} -> stream now {h.norm():.2f}")
    return h


def show_matrix(m: torch.Tensor, title: str) -> None:
    print(title)
    print(" " * 12 + "".join(f"{t:>8}" for t in TOKENS))
    for i, row in enumerate(m.tolist()):
        print(f"{TOKENS[i]:>10}  " + "".join(f"{v:8.3f}" for v in row))


# =================================================================================
# PART 4 -- four experiments that pin down the claims above
# =================================================================================
def experiments(h0: torch.Tensor, blocks: list[Block]) -> None:
    b = blocks[0]

    print("\n" + "=" * 78)
    print("EXPERIMENT 1 -- the FFN sees one token at a time")
    print("=" * 78)
    T = len(TOKENS)
    last = T - 1
    full = ffn(h0, b)
    alone = ffn(h0[2:3], b)  # feed ONLY token 2, a (1, D_MODEL) input
    print(f"ffn(all {T} tokens)[2] vs ffn(just token 2)[0]: max diff {(full[2] - alone[0]).abs().max():.2e}")
    print("Identical. The FFN has no idea the other tokens exist.")

    print("\n" + "=" * 78)
    print("EXPERIMENT 2 -- attention is the only place tokens interact")
    print("=" * 78)
    perturbed = h0.clone()
    perturbed[1] += 1.0  # change token 1 ("capital")
    f_before, f_after = ffn(h0, b), ffn(perturbed, b)
    a_before, a_after = attention(h0, b), attention(perturbed, b)
    print(f"change token 1 ({TOKENS[1]!r}), then look at every later position:")
    print(f"  {'position':>18}{'through ffn':>14}{'through attention':>20}")
    for i in range(2, T):
        f_d = (f_after[i] - f_before[i]).abs().max()
        a_d = (a_after[i] - a_before[i]).abs().max()
        print(f"  {i} ({TOKENS[i]}){'':>{max(0, 11 - len(TOKENS[i]))}}{f_d:>14.2f}{a_d:>20.2f}")
    print("The FFN at a later position doesn't move at all; attention does.")

    print("\n" + "=" * 78)
    print("EXPERIMENT 3 -- the causal mask really blocks the future")
    print("=" * 78)
    future = h0.clone()
    future[last] += 5.0  # wreck the LAST token
    out_before, out_after = attention(h0, b), attention(future, b)
    for i in range(len(TOKENS)):
        d = (out_after[i] - out_before[i]).abs().max()
        print(f"  position {i} ({TOKENS[i]:>4}) changed by {d:.2e}")
    print("Only the last position reacts. Earlier positions cannot see it --")
    print("which is why one forward pass can train on every position at once.")

    print("\n" + "=" * 78)
    print("EXPERIMENT 4 -- why real models need positional information")
    print("=" * 78)
    # Attention as written has no notion of order: it only ever uses dot products
    # between token vectors. Swap two tokens and (ignoring the causal mask, which
    # does know about order) the same vectors get the same treatment.
    perm = [1, 0] + list(range(2, T))
    out_plain = attention(h0, b)
    out_swapped = attention(h0[perm], b)
    print(f"attend(x)[2] vs attend(swap_first_two(x))[2]: max diff {(out_plain[2] - out_swapped[2]).abs().max():.2e}")
    print("Position 2 can't tell 'The capital' from 'capital The' -- the set of earlier")
    print("tokens is the same. Fixing this is the entire job of rotary embeddings")
    print("(see rope_tables / apply_rope in qwen2_forward_explained.py).")


# =================================================================================
def main() -> None:
    gen = torch.Generator().manual_seed(0)
    blocks = [random_block(gen) for _ in range(N_LAYERS)]

    # Embeddings: a lookup table, which you said you've got. One row per token.
    embed = torch.randn(len(VOCAB), D_MODEL, generator=gen)
    token_ids = [VOCAB.index(t) for t in TOKENS]
    h0 = embed[token_ids]  # (T=5, D_MODEL=8)

    print("=" * 78)
    print(f"SEQUENCE {TOKENS}  ->  residual stream {tuple(h0.shape)} (tokens, channels)")
    print("=" * 78)
    h = run_stack(h0, blocks, trace=True)

    print("\n" + "=" * 78)
    print("OUTPUT")
    print("=" * 78)
    print(f"final residual stream {tuple(h.shape)}")
    logits = h @ embed.T  # tied unembedding: score each vocab row against each token
    print(f"logits {tuple(logits.shape)} = (tokens, vocab)")
    probs = torch.softmax(logits[-1], dim=-1)
    print(f"after {TOKENS}, next-token distribution over {VOCAB}:")
    print(f"  {probs}")
    print("(random weights, so the prediction is noise -- the point is the shape)")

    # Cross-check the loop version of attention against the batched one.
    b = blocks[0]
    q = (h0 @ b.W_q).view(len(TOKENS), N_HEADS, HEAD_DIM).transpose(0, 1)
    k = (h0 @ b.W_k).view(len(TOKENS), N_HEADS, HEAD_DIM).transpose(0, 1)
    v = (h0 @ b.W_v).view(len(TOKENS), N_HEADS, HEAD_DIM).transpose(0, 1)
    by_hand = attention_one_head_by_hand(q[0], k[0], v[0])
    batched = torch.softmax(
        (q[0] @ k[0].T / math.sqrt(HEAD_DIM)).masked_fill(
            torch.triu(torch.ones(len(TOKENS), len(TOKENS), dtype=torch.bool), 1), float("-inf")
        ),
        dim=-1,
    ) @ v[0]
    print("\n" + "=" * 78)
    print("SANITY CHECK -- explicit loops vs matmuls")
    print("=" * 78)
    print(f"attention_one_head_by_hand vs the vectorized version: max diff {(by_hand - batched).abs().max():.2e}")
    print("Same computation. Read whichever version you find clearer.")

    experiments(h0, blocks)


if __name__ == "__main__":
    main()
