<h1 align="center">NeuroResilience</h1>

<p align="center">
  <b>What survives when a trained neural network loses part of itself?</b><br>
  A controlled study of structural redundancy, fault tolerance and recovery in deep neural networks
</p>

<p align="center">
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.14.1" src="https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="CUDA 12.6" src="https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-blue"></a>
</p>

<p align="center">
  <a href="paper/neuroresilience.pdf"><b>📄 Read the research paper (PDF, 9 pages)</b></a>
</p>

<table align="center">
  <tr>
    <td align="center" width="33%"><h3>20.9% → 83.3%</h3>ResNet-18 accuracy with 30% of channels masked, after BatchNorm recalibration</td>
    <td align="center" width="33%"><h3>Up to 98.5%</h3>of the <i>lost</i> accuracy regained by fine-tuning with the damage kept in place</td>
    <td align="center" width="33%"><h3>9 models</h3>CNN, ResNet-18 and Vision Transformer, three training seeds each, trained from scratch</td>
  </tr>
</table>

## The question

Trained networks often keep working after some of their internal units are removed. How far that
holds matters for pruning, for hardware fault tolerance and for understanding how much redundancy a
learned representation contains.

Measuring it has a trap. Batch Normalization stores activation statistics during training, and
removing channels makes those statistics outdated. A damaged network can then look far more broken
than its remaining weights are. NeuroResilience separates the two effects: it damages CIFAR-10
classifiers in controlled ways and evaluates them both with the stored statistics and with
statistics re-estimated on training data.

## Key result: stale statistics hide most of the remaining capability

Test accuracy with **30% of convolutional channels** masked at random:

| Architecture | Stored BatchNorm | Recalibrated BatchNorm |
|---|---:|---:|
| CNN | 20.8% | **73.5%** |
| ResNet-18 | 20.9% | **83.3%** |

Recalibration uses **identical checkpoints and identical masks**, and updates **no learned weights**.
It only re-estimates the BatchNorm means and variances from 10,240 training images.

- The two networks look equally fragile with stored statistics. Recalibrated, ResNet-18 is clearly more tolerant.
- Much of the apparent sensitivity of early layers disappears: masking half of the CNN's first
  convolution costs 30.4 accuracy points with stored statistics and 2.6 after recalibration.
- The benefit fades under heavy damage, where most of the lost accuracy cannot be recovered this way.

## Experimental pipeline

```mermaid
flowchart LR
    A[Model training] --> B[Structural ablation]
    B --> C[Robustness evaluation]
    C --> D[BatchNorm recalibration]
    B --> E[Recovery training]
    D --> F[Comparative analysis]
    E --> F
```

| Stage | What was done |
|---|---|
| **Training** | Plain CNN, ResNet-18 and a small ViT on CIFAR-10, 30 epochs each, three seeds per architecture |
| **Ablation** | Convolutional channels (CNN, ResNet-18) or MLP neurons (ViT) masked at 0–90%: at random (five mask seeds), most active first or least active first |
| **Layer sensitivity** | One layer or block damaged at a time |
| **Recalibration** | BatchNorm statistics re-estimated with the mask active (the ViT uses LayerNorm and needs none) |
| **Recovery** | Five epochs of fine-tuning with the mask fixed, compared with an undamaged control |

## Results

### Undamaged baselines

| Architecture | Parameters | Test accuracy |
|---|---:|---:|
| CNN | 2.58 M | 91.9 ± 0.0% |
| ResNet-18 | 11.17 M | 93.0 ± 0.1% |
| Vision Transformer | 3.36 M | 78.1 ± 0.3% |

Mean ± standard deviation over three training seeds.

### Which units are removed matters

Test accuracy at 30% damage, by removal order:

| Architecture (statistics) | Most active first | Random | Least active first |
|---|---:|---:|---:|
| CNN (recalibrated) | 38.6% | 73.5% | 76.8% |
| ResNet-18 (recalibrated) | 59.1% | 83.3% | 87.0% |
| ViT (LayerNorm) | 49.3% | 72.4% | 76.5% |

Removing highly active units first is the most harmful order in all three models.

### Overall robustness

Area under the **retention** curve for random damage from 0 to 90%. Retention is damaged accuracy
divided by the same model's undamaged accuracy; higher is better.

| Architecture | Stored statistics | Recalibrated |
|---|---:|---:|
| CNN | 0.307 | 0.561 |
| ResNet-18 | 0.313 | 0.657 |
| ViT | 0.800 | not applicable |

### Recovery

| Architecture | Damage | Damaged | Recalibrated | Fine-tuned | Lost accuracy regained by fine-tuning |
|---|---:|---:|---:|---:|---:|
| CNN | 30% | 29.1% | 75.2% | 90.0% | 96.9% |
| CNN | 50% | 11.9% | 47.7% | 87.3% | 94.2% |
| ResNet-18 | 30% | 19.8% | 84.0% | 91.9% | **98.5%** |
| ResNet-18 | 50% | 12.3% | 62.5% | 90.0% | 96.2% |
| ViT | 30% | 71.7% | – | 77.8% | 96.3% |
| ViT | 50% | 63.2% | – | 77.3% | 95.5% |

"Damaged", "Recalibrated" and "Fine-tuned" are test accuracies. The last column is the share of the
accuracy lost to damage that fine-tuning wins back, not an accuracy. These runs use one random mask
per model, so they differ slightly from the five-mask averages above.

> **Reading the comparison:** the architectures receive different forms of damage and differ in size
> and baseline accuracy. These results do not rank CNNs, ResNets and Transformers in general. The
> study uses one small dataset and applies established techniques; it does not propose a new method.

## Under the hood

| Area | Implementation in this repository |
|---|---|
| Architectures | CNN, CIFAR-style ResNet-18 and Vision Transformer defined in [`models.py`](models.py) |
| Fault injection | PyTorch forward hooks apply temporary, nested activation masks without editing parameters |
| Importance analysis | Per-unit mean activation computed on training images only |
| Training | Mixed-precision GPU training with AdamW, warm-up and cosine decay in [`train.py`](train.py) |
| Normalisation control | BatchNorm re-estimation with checks that no learned parameter changes |
| Experimental rigour | Fixed seeds, held-out test set, undamaged controls, and assertions that hooks restore the original model |
| Analysis | Spread across training and mask seeds, figures and LaTeX tables generated by [`analysis.py`](analysis.py) |

## Reproducing the experiments

Tested on Windows 11 with Python 3.14 and an NVIDIA RTX 4060 Ti (16 GB). From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Run the scripts in order. The full pipeline takes about three hours.

```powershell
python train.py                 # 9 training runs (~36 min); downloads CIFAR-10
python experiments.py           # ablation, layer sensitivity, recovery (~60 min)
python recalibration.py         # BatchNorm recalibration, all layers (~20 min)
python recalibration_layers.py  # recalibration, single layers and residual stream (~57 min)
python analysis.py              # aggregates results and draws figures
```

Quick pipeline check: `python train.py --smoke`, then `python experiments.py --smoke`.

The processed results behind the paper are in [`results/summary.json`](results/summary.json), so they
can be inspected without running anything. Checkpoints and raw per-run records are not included; each
script generates what the next one needs. `analysis.py` overwrites `summary.json`, and small
numerical differences can occur on other hardware or library versions.

## Repository structure

```text
├── models.py                  # architectures and masking mechanism
├── train.py                   # data loading and baseline training
├── experiments.py             # ablation, layer sensitivity and recovery
├── recalibration.py           # recalibration of all-layer damage
├── recalibration_layers.py    # recalibration of single-layer and residual-stream damage
├── analysis.py                # aggregation and figures
├── results/summary.json       # processed numerical results
├── paper/neuroresilience.pdf  # research paper
├── requirements.txt
└── LICENSE
```

## License

Released under the [MIT License](LICENSE).
