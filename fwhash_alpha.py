"""
fwhash — Hash-Native Multi-Resolution Fast Weights for Sequence Models
=======================================================================

A minimal sequence-model layer combining two complementary memory mechanisms
at multiple n-gram resolutions, all indexed by deterministic hashes of the
local token context:

  ┌─ FAST  (per-sequence, no parameters) ─────────────────────────────────┐
  │   For each n-gram level l, a bucket-sparse causal attention scan      │
  │   as the parallel form of a fast-weight outer-product update.         │
  │   At position t with bucket b_t^l = hash(token[t-l+1..t]), reads      │
  │   the mean of V(x_{s+1}) over earlier positions s where b_s^l == b_t^l│
  │   — i.e. positions sharing the same l-gram suffix. Binds              │
  │   (context → next state) within a single forward; resets each         │
  │   sequence.                                                            │
  └────────────────────────────────────────────────────────────────────────┘
  ┌─ SLOW  (cross-batch, learnable nn.Parameter) ─────────────────────────┐
  │   One (n_buckets, d) embedding table per level, gathered by that      │
  │   level's bucket index. Captures cross-batch n-gram statistics at     │
  │   each resolution — unigram averages, bigram averages, ..., L-gram    │
  │   averages — trained by standard backprop. Zero-init.                 │
  └────────────────────────────────────────────────────────────────────────┘

Output is O(mean_l (fast_l + slow_l)). All levels share a single V and a
single O projection. There is NO inner-loop SGD, NO meta-gradient via
create_graph, NO chunking. The whole model trains end-to-end with AdamW.

The multi-resolution structure mirrors the n-gram-LM tradition: short
n-grams (high count, low specificity) and long n-grams (low count, high
specificity) contribute complementary signal. The model learns its own
soft mixture across resolutions through how it shapes each level's slow
table and the downstream O projection.


Architectural decomposition
---------------------------

    block(ids, x):
        x = x + HashFastWeights(ids, LayerNorm(x))      # multi-res memory
        x = x + FFN(LayerNorm(x))                       # standard MLP
        return x

    HashFastWeights(ids, x):
        for l = 1..L:
            b_l    = ngram_hash(ids, l)                 # cumulative XOR
            attn_l = (b_l[:,t]==b_l[:,s]) ∧ (s<t)       # bucket eq + causal
            fast_l = mean_s attn_l[t,s] · V(x[s+1])     # parallel scan
            slow_l = slow_table_l[b_l]                  # learned embedding
        return O( mean_l (fast_l + slow_l) )


Empirical results (tiny shakespeare, byte-level, 1000 steps, 1×GPU)
-------------------------------------------------------------------

    variant                                       val ppl   it/s   params
    -------------------------------------------   -------   ----   ------
    --no-slow (ablation: pure fast)               11.1      64     1.4M
    bigram hybrid (--n-levels 2)                   8.3      65     3.5M
    multi-res, --n-buckets 512                     8.43     43     3.5M
    default (multi-res L=4, hybrid)                7.29     35     9.8M

At a fixed ~3.5M-param budget the multi-resolution variant lands roughly
equal to the single-resolution (bigram) hybrid: distributing capacity
across n-gram orders doesn't free up quality on this task at this scale.
The multi-resolution win is realized at larger parameter budgets, where
each level has enough discriminating capacity for its order. Multi-res
is best understood as a parameter-scaling axis rather than a free
quality boost — NGP-style.

Diagnostic finding that motivated this design: in earlier inner-loop
fast-weight implementations, per-chunk loss after each inner-SGD step
was approximately constant within a batch. The inner adaptation, while
mechanically alive, contributed little net positive value at this scale.
fwhash collapses that machinery — the parallel-form fast-weight scan plus
a learnable bucket embedding achieves comparable quality with
substantially simpler code: no create_graph meta-gradient, no chunked
autograd, no Triton kernels.


Acknowledgments
---------------

This work was directly influenced by:

  • Fast Weight PKM  (Zhao Tianyu, @ZHAOTING)
      Chunked inner-loop fast-weight learning with create_graph
      meta-gradient. The reference for "true" fast weights — gradient
      steps within the forward that the slow weights then meta-learn
      through. Demonstrated tractability via product-key addressing.
      fwhash collapses the inner loop into the equivalent parallel-form
      scan (Schlag), keeping the slow-table component as a learnable
      bucket embedding.

  • Instant Neural Graphics Primitives  (NVlabs; Müller et al., 2022)
      Multiresolution hash encoding with linear interpolation between
      adjacent buckets. Established that hash-indexed memory can be
      both discretely addressed (for lookup speed) and made
      differentiable in addressing. Our per-level slow_tables are the
      1-D causal-LM analog of NGP's hash grid; the multi-resolution
      structure is taken directly from NGP, with l-gram order playing
      the role of NGP's geometric grid resolution. We retain
      deterministic FNV rather than NGP's lerp-based fractional
      addressing — empirically, the learned addressing did not pay at
      this scale.

Broader lineage: Schmidhuber's fast-weight programmers, Schlag et al.'s
"Linear Transformers Are Secretly Fast Weight Programmers" (2021), and
Katharopoulos et al.'s linear-transformer formulation. All three
establish that the parallel-form fast-weight scan is mathematically
equivalent to a particular attention variant; we bucket-sparsify it via
hashing and stack it across n-gram resolutions.


Quick start
-----------

    python fwhash.py                    # multi-res hybrid (default, L=4)
    python fwhash.py --n-levels 7       # deeper resolution
    python fwhash.py --n-levels 1       # ablation: unigram only
    python fwhash.py --no-slow          # ablation: pure fast weights
    python fwhash.py --steps 1000       # full run
"""

import math
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════
#  Hash-addressed fast weights  (the contribution)
# ═══════════════════════════════════════════════════════════════════

class HashFastWeights(nn.Module):
    """Multi-resolution hash-addressed fast weights, parallel form.

    For each n-gram level l ∈ [1, L], a separate bucket assignment
    b_l = hash(ids[t-l+1..t]) drives both:
      • a bucket-sparse causal attention scan (fast, per-sequence)
      • a learned per-bucket embedding gather (slow, cross-batch; if enabled)

    The L levels' contributions are mean-aggregated and a single shared O
    projection maps back to the residual-stream width.

    Args:
        d:         model width.
        n_buckets: hash table size per level (shared across all levels).
        slow:      if True, allocate one (n_buckets, d) Parameter per level.
        n_levels:  number of n-gram resolutions. Level l covers the
                   l-gram ending at position t. Default 4 (1g..4g).
    """

    # 8 distinct primes; only the first n_levels are used. Treated as
    # FNV-style multipliers, one per position offset in the cumulative XOR.
    _SEEDS = (2654435761,  805459861, 2246822519, 3266489917,
              1597334677, 2024337711, 1815783533, 3014898611)

    def __init__(self, d: int, n_buckets: int = 2048, slow: bool = True,
                 n_levels: int = 4):
        super().__init__()
        assert 1 <= n_levels <= len(self._SEEDS), \
            f"n_levels must be in [1, {len(self._SEEDS)}]"
        self.V = nn.Linear(d, d, bias=False)
        self.O = nn.Linear(d, d, bias=False)
        self.n_buckets = n_buckets
        self.n_levels  = n_levels
        # Per-position-offset hash constants (fixed; no learning).
        self.register_buffer(
            "h_seeds",
            torch.tensor(self._SEEDS[:n_levels], dtype=torch.long))
        # One slow table per level (zero-init -> no slow contribution at start).
        self.slow_tables = (nn.ParameterList([
            nn.Parameter(torch.zeros(n_buckets, d)) for _ in range(n_levels)
        ]) if slow else None)

    def hash_all(self, ids: torch.Tensor) -> torch.Tensor:
        """Cumulative n-gram hash. Returns (B, T, n_levels) bucket indices.

        Level l (1-indexed in docs, 0-indexed here) covers the (l+1)-gram
        ending at position t. Each level's hash extends the previous by
        XOR'ing in one more shifted token, giving cheap incremental
        construction across levels.
        """
        T = ids.shape[1]
        h = ids.long() * self.h_seeds[0]                        # 1-gram
        out = [h % self.n_buckets]
        for k in range(1, self.n_levels):
            shifted = F.pad(ids[:, :T - k], (k, 0)).long()
            h = h ^ (shifted * self.h_seeds[k])                 # extend by 1
            out.append(h % self.n_buckets)
        return torch.stack(out, dim=-1)                         # (B, T, L)

    def forward(self, ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """ids:(B,T) tokens for hashing. x:(B,T,d) hidden states."""
        T = x.shape[1]
        b_all = self.hash_all(ids)                              # (B, T, L)

        # Bind (context) -> NEXT hidden state. Shared across levels.
        v = self.V(F.pad(x[:, 1:], (0, 0, 0, 1)))               # (B, T, d)

        # Strict causal mask, shared across levels.
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril(-1)

        # Accumulate per-level contributions.
        agg = torch.zeros_like(v)
        for l in range(self.n_levels):
            b_l    = b_all[..., l]                              # (B, T)
            match  = b_l.unsqueeze(2) == b_l.unsqueeze(1)       # (B, T, T)
            attn   = (match & causal).float()
            attn   = attn / attn.sum(-1, keepdim=True).clamp(min=1)
            agg    = agg + attn @ v                             # fast_l
            if self.slow_tables is not None:
                agg = agg + self.slow_tables[l][b_l]            # + slow_l

        return self.O(agg / self.n_levels)


# ═══════════════════════════════════════════════════════════════════
#  LM scaffolding — minimal pre-norm transformer, FW block in place of attn
# ═══════════════════════════════════════════════════════════════════

class FWHashBlock(nn.Module):
    """Pre-norm block: LN → HashFastWeights → +residual → LN → FFN → +residual."""

    def __init__(self, d: int, n_buckets: int, ffn_mult: float = 1.5,
                 slow: bool = True, n_levels: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.fw  = HashFastWeights(d, n_buckets, slow=slow, n_levels=n_levels)
        self.ln2 = nn.LayerNorm(d)
        ffn_dim  = int(d * ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d))

    def forward(self, ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = x + self.fw(ids, self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class FWHashLM(nn.Module):
    """Stacked FWHashBlocks with tied input/output embeddings."""

    def __init__(self, vocab: int = 256, ctx: int = 256, d: int = 256,
                 n_layers: int = 4, n_buckets: int = 2048, slow: bool = True,
                 n_levels: int = 4):
        super().__init__()
        self.embed  = nn.Embedding(vocab, d)
        self.pos    = nn.Embedding(ctx,   d)
        self.blocks = nn.ModuleList([
            FWHashBlock(d, n_buckets, slow=slow, n_levels=n_levels)
            for _ in range(n_layers)])
        self.ln_f   = nn.LayerNorm(d)
        self.head   = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight                    # tied

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        x = self.embed(ids) + self.pos(torch.arange(T, device=ids.device))
        for block in self.blocks:
            x = block(ids, x)
        return self.head(self.ln_f(x))


# ═══════════════════════════════════════════════════════════════════
#  Training harness — tiny shakespeare, byte-level
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse
    p = argparse.ArgumentParser(description="fwhash — hash-native fast weights LM.")
    p.add_argument('--steps',     type=int,   default=1000)
    p.add_argument('--bs',        type=int,   default=16)
    p.add_argument('--ctx',       type=int,   default=256)
    p.add_argument('--lr',        type=float, default=3e-4)
    p.add_argument('--d-model',   type=int,   default=256)
    p.add_argument('--n-layers',  type=int,   default=4)
    p.add_argument('--n-buckets', type=int,   default=2048)
    p.add_argument('--n-levels',  type=int,   default=4,
                   help="Number of n-gram resolutions (1..8). "
                        "Level l covers the l-gram ending at each position.")
    p.add_argument('--no-slow',   action='store_true',
                   help="Ablation: disable persistent slow tables (pure fast weights).")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Data ──────────────────────────────────────────────────────────
    print("Loading tiny shakespeare...")
    url = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
           "master/data/tinyshakespeare/input.txt")
    try:
        text = urllib.request.urlopen(url, timeout=10).read().decode('utf-8')
    except Exception:
        text = "".join(chr(np.random.randint(32, 127)) for _ in range(500_000))
    tokens = torch.tensor(list(text.encode('utf-8')), dtype=torch.long).clamp(0, 255)
    split = int(len(tokens) * 0.9)
    train_tok, val_tok = tokens[:split], tokens[split:]
    print(f"Data: {len(train_tok):,} train / {len(val_tok):,} val bytes")

    def get_batch(tok):
        ix = torch.randint(0, len(tok) - args.ctx - 1, (args.bs,))
        x  = torch.stack([tok[i:i + args.ctx]      for i in ix]).to(device)
        y  = torch.stack([tok[i + 1:i + args.ctx + 1] for i in ix]).to(device)
        return x, y

    # ── Model ─────────────────────────────────────────────────────────
    slow  = not args.no_slow
    model = FWHashLM(vocab=256, ctx=args.ctx, d=args.d_model,
                     n_layers=args.n_layers, n_buckets=args.n_buckets,
                     slow=slow, n_levels=args.n_levels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    mode     = "fast + slow hybrid" if slow else "pure fast (ablation)"
    res      = "unigram" if args.n_levels == 1 else f"{args.n_levels}-resolution"
    print(f"fwhash [{mode}, {res}] — d={args.d_model} L={args.n_layers} "
          f"levels={args.n_levels} buckets={args.n_buckets} ctx={args.ctx}")
    print(f"  Params: {n_params:,} ({n_params * 4 / 1e6:.1f} MB)")
    if slow:
        slow_p = sum(p.numel() for n, p in model.named_parameters()
                     if 'slow_tables' in n)
        print(f"  Slow tables: {slow_p:,} params "
              f"({slow_p * 4 / 1e6:.1f} MB across "
              f"{args.n_layers} layers × {args.n_levels} levels)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01)

    # ── Warmup (kernel cache, autograd graph) ─────────────────────────
    print("Warmup...")
    x, y = get_batch(train_tok)
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    optimizer.zero_grad()

    # ── Train ─────────────────────────────────────────────────────────
    print(f"Training {args.steps} steps...")
    model.train()
    t0 = time.time()
    for step in range(args.steps):
        warm = max(1, args.steps // 10)
        if step < warm:
            lr = args.lr * step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            lr   = args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g['lr'] = lr

        x, y   = get_batch(train_tok)
        logits = model(x)
        loss   = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            elapsed = time.time() - t0
            it_s    = (step + 1) / max(elapsed, 1e-3)
            print(f"  step {step:4d} | ce={loss.item():.3f} | "
                  f"lr={lr:.1e} | {it_s:.1f} it/s")

    # ── Eval ──────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        losses = []
        for _ in range(20):
            x, y = get_batch(val_tok)
            losses.append(F.cross_entropy(
                model(x).flatten(0, 1), y.flatten()).item())
        val_loss = sum(losses) / len(losses)
        val_ppl  = math.exp(min(val_loss, 20))

    elapsed = time.time() - t0
    print(f"\n  → val={val_loss:.3f} ppl={val_ppl:.2f} "
          f"({elapsed:.0f}s, {args.steps / elapsed:.1f} it/s)")
    print("\n✨ Done!")


if __name__ == "__main__":
    main()
