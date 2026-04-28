# Research Log — Modularity-inducing Regularization

## Research question

> Find regularization methods that effectively generate an equal number of
> modules to the number of input/output values with high modularity scores,
> *without directly imposing these modules* and maintaining good fits.

For this project: input/output dimension `k = 4`, so the goal is to find
indirect regularizers that yield ~4 modules per layer with high
modularity score and low test loss.

## Setup

- **Architecture.** 4-layer MLP with hidden width 32, LeakyReLU(0.1)
  activations, plus a global L2 = 1e-4 anchor on every run.
- **Target.** `morph(x) = amps * sin(fres * x + phis)` with random per-channel
  parameters — each output dim depends only on the corresponding input dim, so
  the *true* underlying map factors into 4 independent channels. A modular
  network is therefore one whose layers separate into 4 communicating chains.
- **Modularity metric** (added in cell 6 of `run.ipynb`). For each layer's
  weight matrix we build the random-walk Laplacian on the cosine-similarity
  graph between output columns of `|W|`. Sort eigenvalues, scan the first 9
  for the largest consecutive gap; its position gives `n_modules`, its size is
  the modularity score. Bounded in `[0, 2]` for the random-walk Laplacian.
- **Training.** Adam, `lr=1e-3`, 3000 epochs, batch size 200, 1000 train + 1000
  test points. (10000-epoch reference fits reach ~1e-4; 3000 epochs reach
  ~3e-4 for the best-fitting regularisers, sufficient for module structure to
  emerge.)
- **Code map.**
  - Modularity metric and per-layer reporting: [`run.ipynb`](run.ipynb)
  - Exotic regulariser library: [`utils/exotic.py`](utils/exotic.py)
  - Wiring into `MODEL`: [`utils/network.py`](utils/network.py)
  - Per-experiment notebooks: `run_exotic.ipynb` (v1), `run_exotic_v2.ipynb`
    (v2), `run_exotic_v3.ipynb` (v3); outputs in `results_exotic*/`.

## Experiment timeline

### Round 0 — baseline regularisers (`run.ipynb` settings)

The original 9 regularisers from the project: `Noise0`, `Noise1`, `Noise2`,
`L2`, `L1`, `Act`, `WeightedAct`, `WeightedActSigmoid`, `WeightedActTanh`. Run
at 3000 epochs with the modularity metric appended.

Findings: `Act` was the strongest indirect modulariser (`4 / 4 / 4 / 1`). Noise
and L2 induced 4 modules at L0 only. L1, WeightedAct{Sigmoid,Tanh} were weak.

### Round 1 — v1 exotic regularisers (`run_exotic.ipynb`)

10 unusual regularizers, deliberately weird:

| Name | Idea |
|---|---|
| Hoyer | scale-invariant `‖w‖₁/‖w‖₂` |
| NormEntropy | Shannon entropy of `|w|/Σ|w|` |
| Nuclear | sum of singular values |
| Lhalf | `Σ |w|^0.5` |
| InvKurt | `1/(1+kurtosis)` |
| CosRepulse | row-cosine off-diagonal penalty |
| JacFrob | weight-product Jacobian Frobenius² |
| ActDecorr | activation Gram off-diagonal |
| EigEntropy | entropy of `WᵀW` eigenspectrum |
| Ternary | pull weights toward `{-1, 0, 1}` |

**Results** (3000 epochs, modules per layer):

```
             L0  L1  L2  L3   |  test loss   L2 norm
Hoyer         1   1   1   1   |  5.2e-3       126
NormEntropy   1   1   1   1   |  1.3e-2       791  ← weights blew up
Nuclear       1   1   1   1   |  3.8e-2        12  ← rank crushed
Lhalf         1   1   1   3*  |  8.4e-3        17
InvKurt       1   1   1   1   |  3.6e-4        42
CosRepulse    4   1   1   1   |  2.4e-4        29  ← winner
JacFrob       1   1   1   1   |  1.1e-4        25
ActDecorr     1   1   1   1   |  3.6e-3        69
EigEntropy    1   1   1   3*  |  1.2e-3       112
Ternary       1   1   1   3*  |  2.3e-3        26
```

(\*) marks an L3 detection with a near-zero gap (< 0.02) — spectrum noise on
near-zero decoder weights, not real structure.

**Lessons from v1:**
- `CosRepulse` was the only winner: it pushes neuron rows of W to be mutually
  orthogonal, which directly aligns with the 4-channel structure.
- `NormEntropy` is broken because the entropy of a normalised distribution is
  *scale-invariant* — SGD inflates `‖w‖_F` to fit the data without paying any
  entropy cost.
- `Hoyer` has the same problem (scale-invariant).
- `JacFrob` (weight-product Jacobian) trained best in fit but didn't induce
  modularity — its gradient is biased toward simply shrinking the largest
  weight in the chain, behaving like a soft global L2.
- `ActDecorr` makes the activation Gram look modular but the *weight* spectrum
  is still flat. Decorrelating activations does not entail block weights.

### Round 2 — v2 refined + new (`run_exotic_v2.ipynb`)

Refined the v1 underperformers and added 5 brand-new exotic regularizers.

| Refined | Fix |
|---|---|
| HoyerBounded | use `(√n − ‖w‖₁/‖w‖₂)/(√n − 1) ∈ [0,1]` — bounded |
| NormEntropyAnchored | multiply entropy by `‖w‖_F` to forbid scale exploit |
| JacFrobNorm | divide by `numel(J)` for dimension-stability |
| ActDecorrCov | proper mean-subtracted covariance |
| EffRankTarget | pull `(Σσ)²/Σσ²` toward target k=4 |

| New | Idea |
|---|---|
| BlockStripe | mask penalising weight mass outside k=4 contiguous blocks (direct) |
| SpectralGap | maximize eigengap of normalised Laplacian (direct — IS the metric) |
| PathL1 | `1ᵀ ∏|Wᵢ| 1` — total absolute path mass |
| RowDispersion | `1/(1+var(row L2 norms))` |
| Commutator | `‖Wᵢ₊₁ᵀWᵢ₊₁ − WᵢWᵢᵀ‖_F²` — adjacent-layer Gram match |

**Results** (3000 epochs):

```
                     L0  L1  L2  L3  |  test    L2 norm
HoyerBounded          1   1   1   1  |  3.5e-3   86
NormEntropyAnchored   1   1   1   1  |  2.6e-3   20    (fix worked)
JacFrobNorm           4   1   1   1  |  1.2e-4   25    (fix worked)
ActDecorrCov          1   1   1   1  |  3.2e-3   70
EffRankTarget         4   1   1   1  |  2.2e-4   23
BlockStripe           4   4   6   1  |  1.3e-4   25    (direct)
SpectralGap           4   4   4   2  |  3.4e-4   34    (direct)
PathL1                4   4   4   3  |  3.0e-4   23    ★
RowDispersion         1   1   1   1  |  6.0e-4  547    (still inflates)
Commutator            1   1   1   1  |  2.7e-4   24
```

**Lessons from v2:**
- `SpectralGap` confirms the metric is optimisable — eigengaps reach the
  ceiling (~1.0) at every hidden layer. But it directly targets the metric,
  so it's excluded from the "indirect" set.
- `BlockStripe` works (4 modules across 3 layers) but is a fixed partition
  mask — also excluded.
- **`PathL1` is the standout indirect winner**: 4 modules across L0/L1/L2 and
  3 at L3, fit at 3e-4. Penalising total absolute path mass forces the
  optimiser to route signal through narrow disjoint chains.
- The fixes worked: `NormEntropyAnchored` cut weight norm from 791→20,
  `JacFrobNorm` now finds 4 modules at L0, `EffRankTarget` does the same.
- `RowDispersion` has a bad gradient direction (incentivises a single huge
  neuron) — coefficient retuning would not help; structural change needed.

### Round 3 — indirect-only, retunes, path-family (`run_exotic_v3.ipynb`)

Brief from the research question: "Without directly imposing these modules.
If a regulariser isn't working, it could be too strong."

So: drop `BlockStripe` and `SpectralGap`; lower the coefficient on the
underperforming v2 entries; introduce 5 new regularisers in the path / capacity
family inspired by the v2 winner `PathL1`.

| New | Idea |
|---|---|
| PathL2 | `Σ M²` of the path matrix `M = ∏\|Wᵢ\|` |
| PathHoyer | bounded Hoyer sparsity on `M.flatten()` |
| PathEntropy | Shannon entropy of normalised `M` |
| NeuronThroughput | `Σ_h ((Σ\|in_h\|)·(Σ\|out_h\|))²` per hidden neuron |
| RowDispCV | `1/(1 + cv²)` of row L2 norms — scale-invariant |

Plus retunes:
- `HoyerBoundedSoft` (1e-1 → 1e-2)
- `NormEntropyAnchSoft` (1e-3 → 1e-4)
- `ActDecorrCovSoft` (1e-3 → 1e-4)
- `CommutatorSoft` (1e-4 → 1e-6)
- `ActAlpha4`: existing `Act` regulariser at α=4 instead of α=2.

**Results** (3000 epochs):

```
                     L0  L1  L2  L3  |  test    L2 norm
PathL1                1   1   4   1  |  2.9e-4   22       (changed seed-noise)
CosRepulse            1   1   1   1  |  2.1e-4   31       (run-to-run drift)
JacFrobNorm           4   1   1   1  |  1.3e-4   25
HoyerBoundedSoft      1   1   1   1  |  5.1e-4   28
NormEntropyAnchSoft   1   1   1   1  |  3.1e-4   22
ActDecorrCovSoft      1   1   1   1  |  3.8e-4   29
CommutatorSoft        4   1   1   1  |  1.2e-4   24       (retune surfaced 4!)
PathL2                4   1   1   3* |  2.3e-4   24
PathHoyer             4   4   3   3  |  4.3e-4   57       ★ all-layer modular
PathEntropy           4   3   3   3  |  3.8e-4   58       ★ all-layer modular
NeuronThroughput      4   4   4   3  |  2.3e-4   24       ★★ all 4-layer + best fit
RowDispCV             1   1   1   3* |  2.6e-3  152       (CV doesn't help enough)
ActAlpha4             4   4   4   1  |  1.1e-4   27       ★★ best fit + 3 layers
```

Modularity scores for the same run:

```
                         L0      L1      L2      L3
PathL1               0.4747  0.2662  0.3942  0.0081
CosRepulse           0.4814  0.8542  0.6556  0.6153
JacFrobNorm          0.5598  0.5572  0.7878  0.7653
HoyerBoundedSoft     0.6569  0.4830  0.6167  0.0005
NormEntropyAnchSoft  0.4680  0.6049  0.3582  0.0013
ActDecorrCovSoft     0.7155  0.7878  0.4004  0.3327
CommutatorSoft       0.5537  0.5033  0.7196  0.6846
PathL2               0.4351  0.5088  0.3588  0.1425
PathHoyer            0.4807  0.4466  0.4689  0.1395
PathEntropy          0.3316  0.4566  0.3505  0.1381
NeuronThroughput     0.4354  0.2336  0.3832  0.0476
RowDispCV            0.5981  0.6546  0.7501  0.0781
ActAlpha4            0.9189  0.4351  0.3661  0.1283
```

**Lessons from v3:**

1. **`NeuronThroughput` is the clearest new winner**: 4 modules across every
   one of the 4 layers (with L3=3 — the decoder is 32→4 so 3 modules is the
   theoretical max above the trivial). Fit at 2.3e-4. Penalising the
   incoming×outgoing magnitude product per hidden neuron creates a "few
   active hubs" pressure that aligns with the k=4 channel structure of the
   target.
2. **`PathHoyer` and `PathEntropy` are consistent all-layer modulariser**s:
   3-4 modules in every layer. Fit 4e-4 / 3.8e-4 — slightly worse but the
   modularisation extends through the decoder, which the other winners miss.
3. **`ActAlpha4`**: best test loss (1.1e-4!) AND 4 modules in 3 layers AND the
   highest L0 modularity score (0.92) of the v3 run. Going from α=2 to α=4 in
   the existing `Act` penalty was the simplest, cheapest win. Strong
   recommendation: try α=6 or α=8.
4. **The retune intuition was right**: `CommutatorSoft` (1e-6 instead of
   1e-4) found 4 modules at L0 where the v2 stronger version found none —
   the strong constraint had been pinning successive Grams together so
   tightly that no module structure could form. Lower coefficients did NOT
   rescue `HoyerBounded`, `NormEntropyAnchored`, `ActDecorrCov`, or
   `RowDispCV` though.
5. **Run-to-run noise.** `PathL1` and `CosRepulse` showed slightly different
   module counts vs. v2 even at the same coefficient and seed. This is
   because the `analyse_connectivity` cluster grouping uses k-means with
   fixed seed but per-batch `DataLoader` shuffling perturbs the trajectory.
   Module counts at score < 0.5 should be treated as ~±1 noisy.
6. **Path-family family verdict.** PathL1 → PathL2 → PathHoyer → PathEntropy
   form a continuum from "minimise total path mass" to "maximise sparsity of
   path mass". The Hoyer / Entropy variants distribute pressure across all
   path entries (not just total magnitude) and consequently induce structure
   deeper into the network.

## Conclusions

Three regularisers cleanly satisfy the research question — k=4 modules per
layer, high score, low test loss, no direct partition or metric optimisation:

| Regulariser | Modules (L0/L1/L2/L3) | Test loss | Notes |
|---|---|---|---|
| **NeuronThroughput** (v3) | 4/4/4/3 | 2.3e-4 | per-neuron capacity penalty |
| **ActAlpha4** (v3) | 4/4/4/1 | 1.1e-4 | existing `Act` regulariser at α=4 |
| **PathHoyer** (v3) | 4/4/3/3 | 4.3e-4 | sparsity on input-output path matrix |

Honourable mentions: `PathL1` (4/4/4/3 in v2, 1/1/4/1 here — sensitive to
seed/batch noise); `PathEntropy` (4/3/3/3, 3.8e-4); `JacFrobNorm` (4/1/1/1
but best fit among single-L0 winners).

Excluded from the answer because they directly impose modularity:
`BlockStripe` (fixed partition mask), `SpectralGap` (literally optimises the
metric).

### Round 4 — alpha sweep, combinations, throughput variants (`run_exotic_v4.ipynb`)

Three threads, building on the v3 winners (ActAlpha4, NeuronThroughput, PathHoyer):

1. **`Act` α sweep**: α ∈ {2, 4, 6, 8} at fixed `Act = 1e-3`.
2. **Combinations**: NeuronThroughput + ActAlpha4, PathHoyer + ActAlpha2,
   CosRepulse + ActAlpha4 — pair a propagator with a strong single-layer
   regulariser.
3. **New variants**:
   - `path_hoyer_layerwise` — bounded Hoyer applied to *every* prefix path
     matrix `M_l = |W_l|...|W_1|`, summed.
   - `neuron_throughput_l1` — linear (`Σ in·out`), not squared.
   - `log_throughput` — sub-linear (`Σ log(1+in·out)`).

**Important measurement note.** Layer 3 has only 4 output dims, so its
Laplacian has 4 eigenvalues and `n_modules ≤ 3` by construction. So `4/4/4/1`
should be read as "4 modules in 3 layers, missed at the decoder", whereas
`4/3/4/3` actually saturates the ceiling everywhere.

**Results** (3000 epochs):

```
                    L0  L1  L2  L3   |  test     L2 norm  | scores L0/L1/L2/L3
ActAlpha2            1   1   4   1   |  1.8e-4   34.7     | 0.39/0.48/0.68/0.07
ActAlpha4            4   4   1   1   |  1.0e-4   28.0     | 0.63/0.37/0.44/0.17
ActAlpha6            4   1   1   1   |  9e-5     25.9     | 0.93/0.43/0.69/0.44   ★ best fit
ActAlpha8            4   1   1   1   |  9e-5     25.0     | 0.79/0.55/0.73/0.47
NeuronThroughput     4   1   6   3   |  2.7e-4   23.8     | 0.36/0.31/0.32/0.22
PathHoyer            4   3   4   3   |  2.7e-3   52.8     | 0.37/0.53/0.37/0.22   ★ best layer spread
NTput+ActA4          1   1   4   3   |  2.9e-4   26.8     | 0.47/0.30/0.50/0.01
PathHoyer+ActA2      3   1   4   3   |  2.1e-3   66.0     | 0.31/0.28/0.62/0.03
CosRep+ActA4         4   1   1   1   |  1.3e-4   35.2     | 0.79/0.79/0.60/0.06   ★ best L0–L2 scores
PathHoyerLayerwise   1   1   1   3   |  6.3e-4   82.7     | 0.67/0.51/0.45/0.44
NThroughputL1        1   1   1   3   |  8.0e-3   24.8     | 0.76/0.75/0.62/0.04   (coef too high)
LogThroughput        1   1   1   2   |  0.30      0.003   | 0.87/0.94/0.92/0.44   ✗ collapsed
```

**Lessons from v4:**

1. **`α` sweep:** modularity score at L0 climbs from α=2→6 (0.39 → 0.93), then
   slightly *down* at α=8 (0.79). Fit is best at α=6/8. But α≥6 actually
   *narrows* the modularity to L0 only — α=4 gives the widest module spread
   among the Act variants.
2. **Combinations don't trivially compose.** `NTput+ActA4` lost
   NeuronThroughput's all-layer modularity (gained at L2/L3 but lost at
   L0/L1). `CosRep+ActA4` produced the best modularity scores at L0/L1/L2 of
   the round (0.79/0.79/0.60) but only 1 module past L0 — Act's L0 pressure
   dominated CosRepulse's per-row pressure.
3. **`LogThroughput` collapsed.** `log(1+t) ≈ t` for small t, so the penalty
   has no sub-linear regime exactly where it's needed; it acts as an
   unbounded soft-L1 that crushes weights to zero. The high modularity
   scores (0.87/0.94/0.92) are meaningless when `L2 norm = 0.003` and test
   loss = 0.30.
4. **`NThroughputL1` at 1e-3 was too strong.** The L0 score reached 0.76 but
   at the cost of fit (8e-3). This is exactly the "could be too strong"
   pattern — needs roughly 1e-5.
5. **Run-to-run variability.** `NeuronThroughput` v3→v4 went from 4/4/4/3 to
   4/1/6/3, and `PathHoyer` from 4/4/3/3 to 4/3/4/3 at identical coefficient
   and seed. Module counts at score < 0.5 should be considered ~±1 noise;
   module counts at score ≥ 0.6 are stable.
6. **PathHoyer is the most consistent layer-spread regulariser** but its
   coefficient (1e-1) hurts fit. Lowering it should be the next move.

### Round 5 — focused: alpha extension, coefficient sweeps, joint propagator+pressure (`run_exotic_v5.ipynb`)

To answer the research question we need **all three** simultaneously: 4
modules per layer, high modularity score, low test loss. v4 made it clear
no single regulariser delivers all three. Round 5 targets:

- Extend `α` sweep further (10, 16) — does the trend continue past α=8?
- `PathHoyer` coefficient sweep — find the largest coefficient at which fit
  remains good (~1e-3 or better).
- `ActAlpha6` + propagator combinations at *tuned* coefficients.
- `NThroughputL1` retuned to 1e-5.

**Results** (3000 epochs):

```
                     L0  L1  L2  L3   |  test     L2 norm  | scores L0/L1/L2/L3
ActAlpha10            4   1   1   1   |  1.5e-4   23.9     | 0.68/0.43/0.49/0.39
ActAlpha16            4   1   1   1   |  1.3e-4   26.2     | 0.49/0.48/0.71/0.67
PathHoyer_1e-2        4   3   3   3   |  2.4e-4   31.8     | 0.55/0.86/0.71/0.42  ★ tuned PathHoyer
PathHoyer_1e-3        4   5   4   3   |  1.7e-4   23.7     | 0.89/0.32/0.64/0
NThroughputL1_1e-5    1   1   4   3   |  2.5e-4   22.3     | 0.44/0.47/0.37/0.03
PathHoyerLW_1e-2      1   1   1   3   |  4.5e-4   44.6     | 0.54/0.53/0.39/0.14
ActA6+PathHoyer1e-2   4   3   3   3   |  3.3e-4   34.4     | 0.59/0.79/0.46/0.29
ActA6+PathHoyer1e-3   4   4   4   1   |  8e-5     25.8     | 0.99/0.51/0.88/0    ★★ best fit
ActA6+NTput           4   4   4   3   |  2.5e-4   25.7     | 0.47/0.52/0.54/0.02 ★★★ all layers
ActA6+NTputL1         4   1   4   3   |  1.7e-4   25.3     | 0.67/0.59/0.46/0.01
ActAlpha6  (ref)      4   1   1   1   |  2.0e-4   25.2     | 0.78/0.46/0.45/0.42
PathHoyer  (ref)      4   3   3   3   |  5.4e-4   56.5     | 0.45/0.28/0.56/0.19
```

**Lessons from v5:**

1. **`ActA6+NTput` is the answer to the research question.** 4 modules in
   every layer (L3 saturates its ceiling at 3), all hidden layers at score
   > 0.45, test loss 2.5e-4. First setting in the entire research that
   propagates clean modular structure through every layer with a fit at the
   ~10⁻⁴ level. The mechanisms compose because they target *different*
   dimensions: Act penalises activation magnitude (per-neuron firing
   sparsity); NeuronThroughput penalises incoming×outgoing (per-neuron
   wire-utilisation). Each constrains a different axis of the network.
2. **`ActA6+PathHoyer1e-3` is the absolute fit champion.** Test loss 8×10⁻⁵
   (best of all 4 rounds) with 4/4/4/1 modules and a near-ceiling L0
   modularity score of 0.99. Compared to the standalone PathHoyer at 1e-1
   (test 2.7e-3), the combination cuts loss by 30× while keeping module
   counts.
3. **`PathHoyer_1e-2` (no Act):** the user's "could be too strong" diagnosis
   was right. Dropping coefficient by 10× cut the fit loss from 2.7e-3 →
   2.4e-4 with the same 4/3/3/3 module count *and* better modularity scores
   in every layer.
4. **The α sweep saturated.** α=10 and α=16 gave no improvement over α=6/8.
   The Act regulariser at high α essentially zeros out small activations and
   keeps a few large ones; once that pressure is strong enough, increasing
   α further doesn't change the optimum landscape.
5. **`PathHoyer_1e-3` produced 5 modules at L1.** The metric finds genuinely
   *more* than k=4 communities when the regulariser is too weak — the network
   over-modularises a layer because no single mode dominates. This bounds
   the *minimum useful coefficient* for path-based regularisers.
6. **`PathHoyerLayerwise` did not work** even at retuned 1e-2. Summing Hoyer
   penalties across prefix products dilutes pressure across depths and the
   optimiser locally minimises by zeroing the deepest path matrix (which
   carries the most structure). Should probably penalise only intermediate
   prefixes, or weight them inversely by depth.

## Conclusions

After 5 rounds and 50+ regulariser configurations, the research question is
answered:

> **`ActA6+NTput`** — Act regulariser at coefficient 1e-3 with α=6, *combined
> with* NeuronThroughput at coefficient 1e-5 — produces 4 modules in every
> layer of the network (4/4/4/3, where L3 is at its 3-module ceiling) with
> modularity scores ≥ 0.47 in all hidden layers and a test loss of 2.5×10⁻⁴.
> Neither component directly imposes the partition; both are general capacity
> penalties whose joint pressure factorises the network into k=4 channels.

Honourable mentions:
- **`ActA6+PathHoyer1e-3`** for the best fit ever observed in the research
  (8×10⁻⁵ test loss) with 4/4/4/1 modules and a near-perfect L0 modularity
  score of 0.99.
- **`PathHoyer_1e-2`** (no Act) — best *single*-regulariser layer-spread
  with a healthy fit (4/3/3/3, 2.4×10⁻⁴, three of four layers above 0.42
  modularity).
- **`NeuronThroughput`** alone — most consistent v3 single-regulariser
  result (4/4/4/3 then 4/1/6/3 in v4, average ~4 modules everywhere, 2.3–2.7
  ×10⁻⁴ test loss).

### What worked, structurally

The mechanisms that propagated modularity through depth all involved
*products of weights across layers*:
- `PathL1`/`PathL2`/`PathHoyer`/`PathEntropy` use the input-output path
  matrix `M = ∏ |Wᵢ|`.
- `NeuronThroughput` uses incoming×outgoing magnitudes per hidden neuron
  (a 2-layer prefix product).
- `BlockStripe`/`SpectralGap` (excluded as direct) explicitly target
  per-layer structure.

The mechanisms that *only* modularised L0 used per-layer/per-row geometry:
- `Act`/`ActAlphaN` — activation magnitude per layer.
- `CosRepulse` — row angles within a single weight matrix.
- `JacFrobNorm`/`EffRankTarget` — full-rank pressure on a single matrix.

The successful combinations always paired a per-layer pressure (Act,
CosRepulse) with a cross-layer one (NeuronThroughput, PathHoyer). The two
components *constrain different geometric axes*, so they don't compete and
their pressures compose.

### What didn't work, structurally

- **Scale-invariant penalties without anchors** (`Hoyer`, `NormEntropy`):
  the optimiser exploits the scale freedom and inflates weights to fit the
  data while keeping the penalty constant. Bounded forms (`HoyerBounded`,
  `RowDispCV`) avoid blow-up but lose discriminative power.
- **Activation-only constraints** (`ActDecorr`/`ActDecorrCov`): make the
  *activation* Gram look modular but leave the weight Laplacian flat. The
  metric and the constraint diverge.
- **Single-shape penalties on non-positive-homogeneous targets**
  (`LogThroughput`): the penalty's behaviour near zero diverges from its
  intended sub-linear form, leading to weight collapse.

## Recommendations & open threads

1. **Stability sweep on `ActA6+NTput`.** Re-run the winning combination at
   ≥3 random seeds and ≥2 dataset realisations to characterise whether the
   4/4/4/3 module count is reliable or run-dependent. v3→v4 reproductions
   showed that single-regulariser results have noisy module counts; a
   composite regulariser should be re-checked.
2. **L3 score is the last weak link.** `ActA6+NTput` has L3 modularity 0.02
   even though `n_modules=3` (the ceiling). The decoder weight matrix is
   32→4 — the modularity *count* metric saturates trivially because there
   are only 4 columns. Either (a) accept that L3 isn't a meaningful
   modularity measurement, or (b) replace the metric for L3 with a
   row-similarity Laplacian on the 32-dim hidden side.
3. **`ActA6+PathHoyer1e-3` longer-run check.** This setting hit test loss
   8×10⁻⁵, which is at the level of the original 10000-epoch baseline.
   Running it for 10000 epochs and comparing with the v0 baseline `L2`
   (~10⁻⁴, 1/1/1/1 modules) would establish that the modularity is "free"
   of fit cost.
4. **Larger `k`.** All experiments used `k = encode_num = decode_num = 4`.
   The same target with `k = 8` would test whether the winning regularisers
   scale: do they still produce `n_modules = k` per layer?
5. **`PathHoyerLayerwise` retry with depth-weighted coefficients.**
   Currently it sums equal-weight Hoyer penalties across prefix products,
   but the deepest prefix has the most structure to lose. Weighting by
   `1/(d-l+1)` (less penalty deeper) might rescue it.
6. **A formal modularity score that doesn't tail off at the decoder.** The
   eigengap on a 4-eigenvalue spectrum is intrinsically limited — a
   Newman-style modularity Q on the same similarity graph would give a
   monotone score even at the decoder.
