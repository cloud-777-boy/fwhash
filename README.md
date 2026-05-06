# fwhash

Hash-native multi-resolution fast weights for sequence models.

A minimal sequence-model layer that combines two hash-addressed memory
mechanisms across multiple n-gram resolutions:

- **Fast** (per-sequence, no parameters) — bucket-sparse causal attention as
  the parallel form of a fast-weight outer-product scan. At position *t* with
  bucket *b*, reads the mean of `V(x_{s+1})` over earlier positions *s* sharing
  the same bucket. Binds (context → next state) within a single forward;
  resets each sequence.
- **Slow** (cross-batch, learnable) — one `(n_buckets, d)` embedding table
  per n-gram level, gathered by that level's hash bucket. Captures average
  n-gram statistics. Zero-init, trained by standard AdamW.

Output is `O(mean_l (fast_l + slow_l))`. No inner-loop SGD, no
`create_graph`, no chunking. ~50 lines of model code.

## Lineage

fwhash is a synthesis of five lines of work:

| Influence | What fwhash takes | What it drops |
|---|---|---|
| **Fast Weights** (Schmidhuber → Schlag) | Parallel-form scan = attention variant (Schlag 2021) | Explicit inner-loop SGD |
| **Fast Weight PKM** ([@ZHAOTING](https://github.com/ZHAOTING)) | Hash-memory framing, slow tables as meta-learnable init | Chunked inner loop, `create_graph` meta-gradient, learned product keys |
| **Instant NGP** (NVlabs, Müller et al. 2022) | Multi-resolution hash-grid pattern, n-gram order ≡ grid spacing | Lerp-based fractional addressing |
| **Hash attention** (Reformer) | Hash for sparse attention | LSH on learned q/k; we hash raw token n-grams instead |
| **N-gram LMs** | Multi-resolution context structure, table per order | Kneser-Ney smoothing, backoff — replaced by gradient |

## Position in the space

```
                  learned, semantic addressing
                          ↑
                  PKM ────┤
                          │
              Reformer ───┤   (LSH on learned q/k)
                          │
              ────────────┤────────────── 
                          │   fwhash
                          │   • parallel-form fast weights
                          │   • multi-res hash grid (NGP)
                          │   • n-gram structure
                          │
                          ↓
                  fixed, structural addressing
```

## Results

Tiny shakespeare, byte-level, 1000 steps, 1×GPU:

| variant | val ppl | it/s | params |
|---|---|---|---|
| `--no-slow` (ablation: pure fast)   | 11.1      | 64  | 1.4M |
| bigram hybrid (`--n-levels 2`)      | 8.3       | 65  | 3.5M |
| multi-res, `--n-buckets 512`        | 8.43      | 43  | 3.5M |
| default (multi-res L=4, hybrid)     | **7.29**  | 35  | 9.8M |

At a fixed ~3.5M-param budget the multi-resolution variant lands roughly
equal to the single-resolution (bigram) hybrid: distributing capacity
across n-gram orders doesn't free up quality on this task at this scale.
The multi-resolution win is realized at larger parameter budgets, where
each level has enough discriminating capacity for its order. Multi-res
is best understood as a parameter-scaling axis rather than a free
quality boost — NGP-style.

**Diagnostic finding** that motivated this design: in earlier inner-loop
fast-weight implementations, the per-chunk loss after each inner-SGD step
was approximately constant within a batch — the inner adaptation, while
mechanically alive, contributed little net positive value at this scale.
fwhash drops that machinery and uses the equivalent parallel-form scan,
achieving comparable quality with substantially simpler code: no
`create_graph` meta-gradient, no chunked autograd, no Triton kernels.

### FineWeb Parameter Golf Challenge (sp1024 tokenizer), 10-min wallclock cap, 1×GPU

https://github.com/openai/parameter-golf

Integrated into the default OpenAI 2026 speedrun harness (`train_gpt.py`,
9 layers × 512 dim, GQA, Muon, U-Net skips, int8+zlib export). fwhash adds
a slow-table residual on encoder blocks {0,1,2} and decoder block {5},
applied before attention. Training is wallclock-capped at 600s; both runs
hit the cap before completing 20K nominal iterations.

| variant | steps reached | val_bpb (fp32) | val_bpb (int8 roundtrip) | submission size |
|---|---|---|---|---|
| baseline                           | 1175 | 1.3464 | 1.3477 | 13.14 MB |
| fwhash, FWHASH_LR=0.05             | 1210 | 1.3424 | 1.3436 | 14.02 MB |
| fwhash, FWHASH_LR=0.10             | 1221 | 1.3417 | 1.3429 | 13.90 MB |

**Bottom line: marginal improvement, within noise of confounds.** The
~0.005 bpb int8-roundtrip delta at the wallclock cap is real, but at
step 1000 (last apples-to-apples checkpoint) fwhash is 0.0012-0.0013 bpb
*worse* than baseline regardless of FWHASH_LR. fwhash's apparent win
comes from fitting 35-46 more steps in the same 600s, which is itself
partly attributable to torch.compile cache state across runs. Per-step
late-training improvement rate is essentially identical at LR=0.05
(9.14e-5 bpb/step) and LR=0.10 (9.05e-5 bpb/step) — confirming that
slow-table LR is not the bottleneck and that the architecture isn't
buying meaningfully better optimization once both runs are at steady state.

In other words: against a heavily optimized speedrun baseline (Muon,
GQA, U-Net skips, tuned warmdown), adding fwhash does not move the
needle on contest BPB. It adds 657K parameters and ~870 KB of
submission size for a delta indistinguishable from step-time noise.

The contest result doesn't invalidate the architectural contribution,
but it does set expectations: fwhash is a cool *alternative* to Fast
Weight PKM (no inner-loop SGD, no `create_graph`, no learned product
keys, multi-resolution hash addressing, end-to-end training with
standard optimizers) — not a free quality lever to drop into an
already-optimized small-LM speedrun.

## When fwhash might be worth trying

Honest scope. We have positive signal at small scale (byte-level
shakespeare, fixed step count) and within-noise signal at the
modded-nanogpt-style FineWeb 10B speedrun. The places we'd actually
reach for it:

- **Small models without optimal warmup/Muon tuning.** Where the
  baseline isn't already squeezing the residual stream optimally,
  the slow-table residual gave consistent wins on shakespeare.
- **Byte-level / character-level models.** Surface n-gram statistics
  carry more predictive weight at small vocab; that's exactly what the
  multi-resolution hash tables capture.
- **As a teaching artifact for hash-addressed memory.** ~80 lines of
  model code, no exotic dependencies, no inner-loop autograd tricks.

Places we wouldn't reach for it:

- **Already-optimized speedrun baselines.** What we measured here.
  The architectural slack fwhash exploits has likely been captured by
  Muon + GQA + tuned residual mixing. fwhash requires large parameter
  spend on tables, a disadvantage in a parameter-bound contest.
  Augmentations that integrate more deeply with the optimization or
  attention path may still pay off; fwhash specifically does not.
- **Large-scale LMs.** Untested. Slow tables scale linearly with
  `n_buckets × d_feat × layers` and may underutilize at high model
  dim where each row sees few hits per step.

## Open questions

The step-1000 deficit (fwhash 0.0013 bpb worse than baseline at equal
training) deserves a follow-up. Working hypothesis: the proj zero-init
gradient-blocks `slow_table` at step 0 and attenuates its gradient
until proj matures, leaving slow_table to spend early steps moving in
noisy directions. Untested. If true, removing the proj zero-init
should close the step-1000 gap — and the wallclock-capped result
might shift from "within noise" to "real win."

## Further directions

The space of hash-addressed memory for transformers is broader than
what we tested here. fwhash hews close to surface n-gram statistics —
which against optimized baselines may already be efficiently captured
by attention itself. Hash-based fast-weight systems targeting deeper
structure — induction, longer-range associative recall, or augmented
context beyond simple co-occurrence — may pay off more. NGP shows
the multi-resolution hash pattern itself is robust; the open question
is what target signal makes it useful for language modeling.

## Quick start

```bash
python fwhash.py                                   # multi-res hybrid (default, L=4)
python fwhash.py --n-levels 7 --n-buckets 256      # deeper resolution, ~3M params
python fwhash.py --n-levels 1                      # ablation: unigram only
python fwhash.py --no-slow                         # ablation: pure fast weights
python fwhash.py --steps 1000                      # full run
```

## Acknowledgments

Direct influences:

- **Instant Neural Graphics Primitives** — NVlabs ([@nvlabs](https://github.com/nvlabs)),
  Müller, Evans, Schied, Keller (2022) — for the multi-resolution hash
  encoding pattern. fwhash's per-level slow tables are the 1-D causal-LM
  analog of NGP's hash grid; n-gram order plays the role of NGP's geometric
  grid resolution.

- **Fast Weight PKM** — Zhao Tianyu ([@ZHAOTING](https://github.com/ZHAOTING))
  for the chunked inner-loop fast-weight learning with `create_graph=True`
  meta-gradient. fwhash collapses the inner loop into the equivalent
  parallel-form scan, keeping the slow-table component as a learnable
  bucket embedding.

- **OpenAI Parameter Golf Team** — inspiration for the build, strong
  and public benchmark for testing during development, enjoyable target
  task.

Broader lineage: Schmidhuber's fast-weight programmers, Schlag et al.'s
*Linear Transformers Are Secretly Fast Weight Programmers* (2021), and
Katharopoulos et al.'s linear-transformer formulation.

built by **Mage** @cloud-777-boy with help from Claude
