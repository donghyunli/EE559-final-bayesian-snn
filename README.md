# EE559 Final Project — Bayesian Spiking Neural Networks with Mixture-of-Softmaxes Heads

Donghyun Lee · USC ID 1137644992 · Spring 2026

A pure-NumPy ablation study comparing six MNIST classifiers on the same
784→256→128→10 backbone:

| Model            | Backbone | Output head        | Uncertainty                |
|------------------|----------|--------------------|----------------------------|
| Det-ANN          | MLP      | softmax            | none (max-softmax only)    |
| Bayes-ANN        | MLP      | softmax            | epistemic                  |
| Det-SNN          | LIF SNN  | softmax            | none                       |
| Bayes-SNN        | LIF SNN  | softmax            | epistemic                  |
| MDN-SNN          | LIF SNN  | mixture of K=3 sm. | multi-modal aleatoric      |
| Bayes+MDN-SNN    | LIF SNN  | mixture of K=3 sm. | epistemic + multi-modal al.|

No external ML framework is used: only `numpy` (and `matplotlib` for figures).
BPTT through T=8 timesteps, ATan surrogate gradient, Bayes-by-Backprop
variational inference, and Mixture-of-Softmaxes loss are all derived
analytically and implemented from scratch. Numeric gradient checks pass at
1e-3 tolerance (BBB) and 1e-4 (MoS).

See `EE559_finalreport.tex` (compiled PDF separately) for the full write-up
and `results_summary.md` for the consolidated number tables.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib   # matplotlib only required for figures.py
```

Tested with Python 3.9, NumPy 2.x, matplotlib 3.9. No GPU required.

---

## Quick verification (uses included pretrained weights, ~1 min)

The `*_weights.npz` files in this folder are the trained checkpoints used to
produce every number in the report. With them you can re-create the test
metrics in Tab.~1 directly:

```bash
# 1. Decompress MNIST .gz files into .npy (one-time, ~10 s)
python data/convert.py

# 2. Re-evaluate per-class precision / recall / F1 on the 10k test set
python eval_metrics.py
```

The expected output matches Tab.~1 of the report exactly (Det-ANN 97.55%,
MDN-SNN 97.35%, Bayes+MDN-SNN 96.11% mean / 96.19% MC, etc.).

To regenerate the other result tables and figures from the saved weights:

```bash
python noise_sweep.py    # noise robustness sweep -> noise_sweep.npy
python ood_all_snn.py    # 4-way OOD comparison   -> ood_all_snn.npy
python energy.py         # 6-way energy table     -> energy_six.npy
python figures.py        # all PNG figures
```

---

## Full reproduction (retrain everything, ~15 min on CPU)

```bash
python data/convert.py        # decompress MNIST
python train.py               # Det-SNN              -> snn_weights.npz, history.npy
python bayes_train.py         # Bayes-SNN            -> bayes_weights.npz, history_bayes.npy
python ann_train.py           # Det-ANN + Bayes-ANN  -> ann_weights.npz, bayes_ann_weights.npz
python mdn_train.py           # MDN-SNN + Bayes+MDN  -> mdn_snn_weights.npz, bayes_mdn_snn_weights.npz
python eval_metrics.py        # per-class metrics
python noise_sweep.py         # noise robustness
python ood_all_snn.py         # OOD uncertainty
python energy.py              # 6-way energy table
python figures.py             # figures used in the report
```

Training is fully deterministic given the seeds inside each script
(`np.random.seed(42)` for the SNN/ANN trainers, `seed=42` plus a NumPy
generator for the Bayesian variants). Re-running should reproduce the report
numbers within floating-point round-off.

---

## File map

### Source code (read bottom-up; each layer imports only from layers above)

| File | Role |
|------|------|
| `surrogate.py`       | ATan / Sigmoid surrogate gradients for the spike Heaviside |
| `neurons.py`         | LIF neuron with backward through time |
| `layers.py`          | Deterministic dense layer (used by SNN, ANN, MDN heads) |
| `bayes_layers.py`    | Bayes-by-Backprop dense layer (μ + softplus(ρ)·ε reparameterization, analytic KL) |
| `mdn.py`             | Mixture-of-Softmaxes loss + predict + numerically checked gradients |
| `network.py`         | `SpikingNet` (deterministic SNN) |
| `bayes_network.py`   | `BayesianSpikingNet` |
| `mdn_network.py`     | `MDNSpikingNet`, `BayesianMDNSpikingNet` |
| `ann.py`             | `ANN`, `BayesianANN` (iso-architecture baselines) |
| `train.py`           | Adam, softmax/CE, MNIST loader; trains Det-SNN |
| `bayes_train.py`     | Bayes-SNN training, MC inference helpers, weight save/load |
| `mdn_train.py`       | MDN-SNN and Bayes+MDN-SNN training |
| `ann_train.py`       | ANN and Bayesian-ANN training |
| `models_registry.py` | Unified loader: `load_all()` returns name → {predict_mean, predict_mc} |
| `metrics.py`         | Confusion matrix, per-class precision/recall/F1, macro/weighted averages |
| `eval_metrics.py`    | Per-class metrics for all six trained models |
| `bayes_ood.py`       | OOD set construction and a single-model OOD eval helper |
| `ood_all_snn.py`     | 4-way OOD uncertainty comparison across all SNN variants |
| `noise_sweep.py`     | Accuracy and epistemic vs Gaussian input-noise σ for all six models |
| `energy.py`          | 6-way Horowitz-45nm energy model (incl. MDN heads & Bayesian sampling overhead) |
| `figures.py`         | Generates every PNG referenced in the report (and three extras for slides) |

### Trained model weights (included; produced by the four training scripts)

`snn_weights.npz`, `bayes_weights.npz`, `ann_weights.npz`,
`bayes_ann_weights.npz`, `mdn_snn_weights.npz`, `bayes_mdn_snn_weights.npz`

### Result artifacts (included; produced by eval scripts; consumed by `figures.py`)

`history*.npy` (per-epoch train/test acc), `metrics_summary.npy`,
`noise_sweep.npy`, `ood_all_snn.npy`, `energy_six.npy`

### Figures (PNG @ 200 dpi, referenced by the LaTeX report)

`fig_spike_raster.png`, `fig_training_curves.png`, `fig_noise_robustness.png`
are referenced in the report. `fig_pareto.png`, `fig_mdn_components.png`,
`fig_confusion.png`, `fig_ood_uncertainty.png` are extras kept for the
presentation deck.

### Data (raw MNIST; .gz files are small enough to commit)

`data/*.gz` are the raw MNIST archives. `data/convert.py` decompresses them
into `data/X_{train,test}.npy` and `data/y_{train,test}.npy` (the .npy
files are not committed because `X_train.npy` is 179 MB).

### Documentation

- `README.md`               — this file
- `results_summary.md`      — every number in the report, in plain markdown

---

## Implementation notes

- **All math is from scratch.** BBB reparameterization gradient
  `∂L/∂μ`, `∂L/∂ρ` and the analytic KL gradients to the prior are derived in
  the report (§3.2); their correctness is verified by finite-difference
  checks (`|Δ| < 2e-3`). Same for MDN: the responsibility-weighted gradient
  `∂NLL/∂z_k = β_k(s_k - 𝟙{c=y})` and `∂NLL/∂π̃_k = π_k - β_k`
  match numeric gradients at `|Δ| < 1e-4`.
- **One weight sample per forward pass.** The Bayesian models draw a single
  weight sample per minibatch and reuse it across all T SNN timesteps.
  This keeps the ELBO unbiased while preserving the temporal credit
  assignment through `LIFNeuron.backward`.
- **KL annealing.** The KL coefficient is linearly ramped from 0 to 1 over
  the first two epochs, then weighted by `1/n_minibatches`. This stabilises
  early training and lets the data-loss dominate before the prior pulls.
- **MDN head.** Only the final layer is split into K logit heads + K mixing
  weights; the SNN/ANN backbone is unchanged. With K=3, the head adds
  ≈1% parameters and changes per-inference energy by <0.5% (Tab. 1, 2 of
  the report).
- **Energy model.** Per-inference cost uses the Horowitz 45 nm 32-bit FP
  numbers (4.6 pJ MAC, 0.9 pJ AC) [3]. Bayesian inference cost adds an MC
  multiplier M and a per-parameter sampling overhead of 3 MAC-equivalents
  (softplus + Gaussian RNG + fused multiply-add).

---

## License & citation

Course project for USC EE559 / CSCI 559 (Spring 2026). Implemented entirely
from scratch in NumPy. External references cited in the final report.
