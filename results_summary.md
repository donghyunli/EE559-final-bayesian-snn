# EE559 Final Project — Results Summary

All numbers below come from `*.npy` artifacts produced by the scripts in this
repository. Last regenerated on the same machine that produced this file.

## Setup

- Architecture: 784 → 256 → 128 → 10
- T = 8 timesteps, batch size 128, Adam (lr 1e-3, β1 0.9, β2 0.999), 5 epochs
- LIF: τ = 0.5, V_th = 1.0, ATan surrogate (α = 2)
- BBB: Gaussian prior σ_p = 1.0, ρ_init = -5.0 (initial σ ≈ 6.7e-3),
  KL weight annealed linearly from 0 to 1 over the first 2 epochs,
  then divided by the number of mini-batches
- MDN: K = 3 mixture-of-softmaxes components
- Bayesian inference: M = 10 MC weight samples
- Energies: Horowitz 45 nm, MAC = 4.6 pJ, AC = 0.9 pJ; sampling overhead
  3 MAC-equivalents per parameter per MC sample

## Final test metrics (mean prediction)

| Model            | Accuracy | Macro-F1 | Weighted-F1 |
|------------------|---------:|---------:|------------:|
| Det-ANN          |  97.55%  |  0.9754  |   0.9755    |
| Bayes-ANN        |  96.16%  |  0.9613  |   0.9615    |
| Det-SNN          |  97.07%  |  0.9705  |   0.9707    |
| Bayes-SNN        |  96.27%  |  0.9624  |   0.9628    |
| MDN-SNN (K=3)    |  97.35%  |  0.9734  |   0.9735    |
| Bayes+MDN-SNN    |  96.11%  |  0.9607  |   0.9611    |

MC averaging (M=10) on the Bayesian models:
| Model              | Accuracy (MC) | Macro-F1 (MC) |
|--------------------|--------------:|--------------:|
| Bayes-ANN (MC)     |   95.09%      |   0.9504      |
| Bayes-SNN (MC)     |   96.25%      |   0.9622      |
| Bayes+MDN-SNN (MC) |   96.19%      |   0.9615      |

## Energy / inference (M = 10 for Bayesian)

| Model            | Energy / inference | vs Det-ANN | vs Det-SNN |
|------------------|-------------------:|-----------:|-----------:|
| Det-ANN          |       1.080 μJ     |    1.00×   |    4.69×   |
| Bayes-ANN (MC)   |      43.249 μJ     |   40.05×   |   ~187×    |
| Det-SNN          |     230.06 nJ      |    0.213×  |    1.00×   |
| Bayes-SNN (MC)   |      34.584 μJ     |   32.02×   |  150.33×   |
| MDN-SNN (K=3)    |     229.72 nJ      |    0.213×  |    1.00×   |
| Bayes+MDN-SNN    |      35.020 μJ     |   32.43×   |  152.21×   |

Forward-only ratios (sampling overhead excluded):
- Bayes-SNN_fwd / Bayes-ANN_fwd = 0.198
- Bayes+MDN_fwd / Bayes-ANN_fwd = 0.200

## Noise robustness (Gaussian noise σ added to inputs, clipped to [0,1])

Mean-prediction accuracy (%):
|  σ  | Det-ANN | Bayes-ANN | Det-SNN | Bayes-SNN | MDN-SNN | Bayes+MDN |
|----:|--------:|----------:|--------:|----------:|--------:|----------:|
| 0.0 |  97.10  |   96.10   |  97.50  |   96.10   |  97.45  |   96.10   |
| 0.1 |  96.00  |   95.50   |  95.10  |   94.10   |  95.35  |   95.35   |
| 0.2 |  87.95  | **94.15** |  85.10  |   82.30   |  88.10  |   90.80   |
| 0.3 |  66.40  | **90.20** |  68.35  |   63.70   |  71.65  |   74.55   |
| 0.5 |  40.05  | **68.70** |  41.65  |   32.75   |  45.50  |   38.25   |
| 1.0 |  17.90  | **41.60** |  20.60  |   12.15   |  24.45  |   16.45   |

Bayesian models (MC accuracy) and epistemic uncertainty:
|  σ  | Bayes-ANN acc / ep | Bayes-SNN acc / ep | Bayes+MDN acc / ep |
|----:|-------------------:|-------------------:|-------------------:|
| 0.0 |   95.45 / 0.113    |   96.10 / 0.126    |   95.95 / 0.117    |
| 0.1 |   94.70 / 0.150    |   96.70 / 0.160    |   95.75 / 0.142    |
| 0.2 |   92.80 / 0.200    |   92.15 / 0.227    |   95.25 / 0.193    |
| 0.3 |   83.00 / 0.267    |   81.45 / 0.274    |   91.10 / 0.245    |
| 0.5 |   63.20 / 0.408    |   60.90 / 0.350    |   72.45 / 0.317    |
| 1.0 |   39.15 / 0.611    |   32.20 / 0.477    |   38.90 / 0.396    |

## OOD uncertainty (epistemic, in nats; ID baseline in parentheses)

| OOD set         | Det-SNN ep / ratio | Bayes-SNN ep / ratio | MDN-SNN ep / ratio | Bayes+MDN ep / ratio |
|-----------------|-------------------:|---------------------:|-------------------:|---------------------:|
| ID baseline     |  0.008  / 1.00x    |   0.134 / 1.00x      |  0.008 / 1.00x     |   0.131 / 1.00x      |
| OOD-noise σ=0.5 |  0.123  / 16.10x   |   0.388 / 2.89x      |  0.125 / 16.02x    |   0.335 / 2.55x      |
| OOD-invert      |  0.040  / 5.22x    |   0.732 / 5.45x      |  0.052 / 6.68x     |   0.730 / 5.56x      |
| OOD-rot90       |  0.064  / 8.41x    |   0.507 / 3.77x      |  0.068 / 8.74x     |   0.489 / 3.72x      |
| OOD-uniform     |  0.173  / 22.63x   |   0.409 / 3.05x      |  0.221 / 28.25x    |   0.342 / 2.61x      |

Note: Det/MDN-SNN ratios look large but baselines are near zero (only Poisson
encoding noise contributes). Absolute epistemic is what's comparable. Bayesian
variants give 3–10× larger absolute model uncertainty signal.

## SNN firing rates (per neuron per timestep)

| Model            | input r0 | L1 r1  | L2 r2  |
|------------------|---------:|-------:|-------:|
| Det-SNN          |  0.133   | 0.155  | 0.163  |
| Bayes-SNN        |  0.133   | 0.087  | 0.089  |
| MDN-SNN          |  0.133   | 0.141  | 0.145  |
| Bayes+MDN-SNN    |  0.133   | 0.090  | 0.087  |

→ Bayesian KL regularization further sparsifies spike activity (~45% reduction
in L1/L2 firing rate vs deterministic), giving extra forward-energy savings.

## MDN K=3 component utilization

Mean π across 5,000 test images: [0.27, 0.33, 0.40] (well-balanced)
Entropy of mean π: 1.087 nats ≈ log(3) = 1.099 (near-maximum)
Per-class dominant component:
- digit 0/5/6 → component 2
- digit 2/3   → component 1
- digit 4/9   → component 0
- digit 1/7/8 → mixed

→ All three mixture components are actively used and the model has
organized the latent space class-wise.
