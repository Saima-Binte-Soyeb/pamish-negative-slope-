# PAMish: A Learnable Negative Slope for Smooth Activations in Deep Plain Networks

Code and per-run results for the paper *"A Learnable Negative Slope Reduces the
Learning-Rate Sensitivity of Smooth Activations in Deep Fully Connected Networks"*.

PAMish extends Mish with a learnable negative slope and a learnable gating parameter:

```
f(x) = x * tanh(softplus(beta * x)) + alpha * min(0, x)
```

`alpha` and `beta` are learned per layer (init `beta = 1`, `alpha0 = 0.25`).
With `alpha = 0` and `beta = 1`, PAMish reduces to Mish.

## Repository structure

```
pamish-negative-slope/
├── README.md
├── notebooks/   # all experiment notebooks (Kaggle / Colab)
└── results/     # per-run CSV files produced by the notebooks
```

## Notebooks and the results they produce

| # | Notebook | Experiment | Paper |
|---|----------|------------|-------|
| 1 | `activation-function-seeds-ablation.ipynb` | MNIST depth sweep (15–25 layers): ReLU, Swish, Mish, PAMish (α0 = 0), 3 seeds | Table II, Fig. 3 |
| 2 | `mnist-baseline-prelu-kaggle.ipynb` | Leaky ReLU and PReLU on MNIST | Table III |
| 3 | `mnist-pamish-a025-kaggle.ipynb` | PAMish (α0 = 0.25) on MNIST, learned parameters | Table III, Sec. IV-K |
| 4 | `mnist-ablation-kaggle.ipynb` | Ablation: β only, α only (α0 = 0) | Fig. 4, Sec. IV-E |
| 5 | `mnist-gradnorm-kaggle.ipynb` | Hidden-layer gradient norms (20 and 24 layers) | Sec. IV-I |
| 6 | `cifar10-resnet20-pamish.ipynb` | CIFAR-10 / ResNet-20: ReLU, Swish, Mish, PAMish (α0 = 0), PMish | Table IV |
| 7 | `cifar10-prelu-pamish025-kaggle.ipynb` | CIFAR-10 / ResNet-20: PReLU, PAMish (α0 = 0.25) | Table IV |
| 8 | `mnist-reviewer-controls-kaggle.ipynb` | Strong recipe, fixed slopes, GELU, ELU, validation split for α0, seven seeds at 23–25 layers, activation-input diagnostics | Table V, Sec. IV-F |
| 9 | `fmnist-smu-acon-kaggle.ipynb` | Fashion-MNIST (both recipes); SMU and ACON-C on MNIST | Table VII, Table V |
| 10 | `mnist-mechanism-kaggle.ipynb` | Slope-region test (near / far), Swish + α, GELU + α | Table VIII |
| 11 | `mnist-lr-window-kaggle.ipynb` | Learning rates 0.003–0.1 at 25 layers; slope windows (−1, 0) and (−2, 0) | Table VI, Table VIII |
| 12 | `mnist-review-runs-kaggle.ipynb` | Offset-free slope windows, α ≥ 0, α-only ablation with α0 = 0.25 | Table VIII, Sec. IV-E, IV-K |

## Setup

- **MNIST / Fashion-MNIST:** Keras 3 (TensorFlow backend), Kaggle or Colab GPU (T4 / P100).
- **CIFAR-10:** PyTorch, Colab or Kaggle GPU (T4).
- Python packages: `numpy`, `pandas`, `matplotlib`, `scipy`, `keras`, `tensorflow`, `torch`, `torchvision`.

Datasets are downloaded automatically by Keras / torchvision.

## Training recipes

| Setting | Details |
|---------|---------|
| MNIST / Fashion-MNIST, plain recipe | 2 conv layers (20 and 50 filters, 5×5) + L ∈ {15, …, 25} dense layers of 500 units, each followed by batch normalization, the activation and dropout 0.25; SGD, lr 0.01, no momentum, batch 128, 10 epochs, default initialization |
| MNIST / Fashion-MNIST, strong recipe | Same network with He initialization, SGD momentum 0.9 and a single dropout before the classifier |
| CIFAR-10 | ResNet-20, SGD, lr 0.1, momentum 0.9, weight decay 5e-4, batch 128, cosine schedule, 50 epochs, random crop and flip |

## How to run

1. Open a notebook on Kaggle or Colab and enable a GPU.
2. Set `QUICK = True` for a short test, then `QUICK = False` for the full run.
3. On Kaggle, use **Save Version → Save & Run All (Commit)** for long runs.
4. Results are appended to a CSV after every run, so an interrupted run can be
   resumed by uploading the CSV and running again; finished runs are skipped.

## Notes

- Reported accuracy is the **final-epoch test accuracy**.
- Standard deviations are **sample standard deviations** over seeds (n = 3 unless noted).
- Runs used Colab and Kaggle GPUs without deterministic kernels, so exact numbers
  may differ slightly between runs.
