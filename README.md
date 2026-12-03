# EGENet

**Efficient GPU-Embedded Network for Real-Time Traffic Sign Classification**

[![Springer Nature](https://img.shields.io/badge/SN%20Computer%20Science-Vol.%207%2C%20Art.%2012%20(2026)-006699.svg)](https://link.springer.com/article/10.1007/s42979-025-04634-6)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs42979--025--04634--6-blue.svg)](https://doi.org/10.1007/s42979-025-04634-6)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)

[Miguel Lopez-Montiel](https://github.com/mmontielpz), Ulises Orozco-Rosas, Moisés Sánchez-Adame, Oscar Montiel, Kenia Picos, Juan J. Tapia

*Instituto Politécnico Nacional (CITEDI-IPN) & CETYS Universidad, Tijuana, México*

**Published in *SN Computer Science*** (Springer Nature), Volume 7, Issue 1, Article 12 (2026). Published online December 18, 2025.

[Published Article (Springer Nature)](https://link.springer.com/article/10.1007/s42979-025-04634-6) · [DOI](https://doi.org/10.1007/s42979-025-04634-6) · [Citation](CITATION.cff) · [LISAC Dataset](https://www.kaggle.com/datasets/mmontiel/lisac-traffic-sign-classification-dataset)

---

<p align="center">
  <img src="assets/egenet-architecture.png" alt="EGENet implementation-grounded architecture diagram showing EBlock and ADDSC modules" width="100%">
</p>
<p align="center">
  <em>Original implementation-grounded architecture diagram derived directly from <a href="modules/model.py">modules/model.py</a>, <a href="modules/block.py">modules/block.py</a>, and <a href="config/default_config.py">config/default_config.py</a> (Medium 224 × 224 configuration).</em>
</p>

## Research Motivation

Traffic Sign Classification (TSC) is a core perception task for autonomous driving and intelligent transportation systems. High-accuracy desktop CNN architectures frequently exceed the compute, memory, and power limits of real-time edge accelerators. **EGENet** investigates a lightweight convolutional architecture and hardware-aware evaluation methodology targeting real-time inference (`> 30 FPS`) and high classification accuracy on constrained GPU-embedded platforms such as NVIDIA Jetson devices.

## Scientific Contributions

| Component | Implementation | Role in Published Study (`DOI: 10.1007/s42979-025-04634-6`) |
| --- | --- | --- |
| **EGENet** | [modules/model.py](modules/model.py), [config/default_config.py](config/default_config.py) | Scalable non-residual CNN backbone dynamically configuring stacked efficient blocks for `Tiny` (`28 × 28`), `Small` (`112 × 112`), and `Medium` (`224 × 224`) input resolutions, followed by `AvgPool2d` and a linear classifier head. |
| **ADDSC** | `ADDSBC` in [modules/block.py](modules/block.py) | **Asymmetric Depth Dilated Separable Convolution** combining sequential depthwise asymmetric dilated convolutions (`1×3`/`3×1` at `d=1`, `1×5`/`5×1` at `d=2`, `1×7`/`7×1` at `d=3`) with `1×1` pointwise mixing to preserve receptive field while reducing parameters and latency. |
| **EBlock** | `EGEBlock` in [modules/block.py](modules/block.py) | Lightweight non-residual feature extraction block combining `1×1` downsampling expansion, `ADDSC` (for feature maps `> 7`), `BatchNorm2d`, and `LeakyReLU`. |
| **Hardware-Aware Evaluation** | [py/perf.py](py/perf.py), [modules/performance.py](modules/performance.py) | Joint evaluation of classification accuracy, model inference throughput (FPS), parameter count, and deployment feasibility across workstation and embedded NVIDIA Jetson GPUs, paired with non-parametric statistical comparisons ([py/h_test.py](py/h_test.py), [py/c_interval.py](py/c_interval.py)). |

## Representative Benchmark Results

> **Verification & Scope Note:** The results below are **publication/manuscript-reported model inference metrics** — they have **not** been independently reproduced in this archival repository update, and pretrained checkpoints are not included. Model inference FPS measures network forward-pass throughput under the study's benchmark protocol, **not** end-to-end camera/application pipeline throughput.
> - **Directly verified in the public Springer Nature abstract:** Medium (`224 × 224`) GTSRB accuracy (`99.58%`), LISAC accuracy (`98.18%`), Jetson AGX Xavier (`253 FPS`), Jetson Nano (`90 FPS`), and desktop RTX 2080 parameter reduction (`24M` fewer parameters, `2.59×` speedup).
> - **Manuscript-reported (Table 8 of supplied manuscript; full publisher PDF is subscription-gated):** Tiny (`28 × 28`), Small (`112 × 112`), and RTX 2080 FPS entries below.

### GTSRB (43 Classes)

| Configuration | Input Resolution | Accuracy | RTX 2080 (Inference FPS) | Jetson AGX Xavier (Inference FPS) | Jetson Nano (Inference FPS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Tiny** | `28 × 28` | `89.87%` | `1,897` | `594` | `262` |
| **Small** | `112 × 112` | `98.90%` | `948` | `295` | `126` |
| **Medium** | `224 × 224` | `99.58%` | `766` | `253` | `90` |

### LISAC (15 Classes)

- Reported classification accuracy: **`98.18%`** (verified in the published Springer Nature abstract). Consult the [published article](https://doi.org/10.1007/s42979-025-04634-6) for full experimental protocols, per-configuration comparisons, and statistical tests.

## Hardware & Experimental Context

| Platform | Role in Published Study |
| --- | --- |
| **Workstation GPU** | NVIDIA GeForce RTX 2080 (training & desktop inference benchmark) |
| **Embedded High-Tier** | NVIDIA Jetson AGX Xavier (embedded real-time inference evaluation) |
| **Embedded Low-Power** | NVIDIA Jetson Nano (constrained-resource inference evaluation) |

- **Historical software stack ([setup/egenet.yml](setup/egenet.yml)):** Python `3.8.17`, PyTorch `1.11.0`, CUDA `11.3` wheels (`torchvision`, `yacs`, `scikit-learn`, `scipy`, `matplotlib`).

## Installation & Usage

This repository preserves the original PyTorch research implementation. The scripts require **CUDA** by default.

```bash
git clone https://github.com/mmontielpz/egenet.git
cd egenet
conda env create -f setup/egenet.yml
conda activate egenet
```

> **Environment limitations:** [setup/egenet.yml](setup/egenet.yml) contains Linux `x86_64` package pins and an original machine-specific `prefix:` line — review or remove that prefix before creating the environment and configure the matching PyTorch CUDA wheel index. NVIDIA Jetson (ARM64) devices require platform-specific L4T/JetPack PyTorch builds.

### Datasets

- **[GTSRB](https://benchmark.ini.rub.de/):** German Traffic Sign Recognition Benchmark (`43` classes).
- **[LISAC](https://www.kaggle.com/datasets/mmontiel/lisac-traffic-sign-classification-dataset):** Classification-oriented derivative of the LISA Traffic Sign dataset (`15` classes).

Prepare datasets externally under `data/gtsrb/` or `data/lisaC/`. Each directory requires semicolon-delimited `gt_train.csv`, `gt_valid.csv`, and `gt_test.csv` files containing `filename` and `label` columns (relative paths); evaluation also reads `gt_dataset.csv`. Original preparation notebooks are in [nb/](nb/).

### Training & Evaluation

Run Python entry points from the `py/` directory so the original `pathmagic` helpers resolve `data/`, `train/`, and `results/` relative to the repository root:

```bash
mkdir -p train results
cd py
python train.py --dataset_name gtsrb --num_epochs 100
python test.py --dataset_name gtsrb
python eval.py --dataset_name gtsrb
```

Pass `--dataset_name lisaC` for LISAC. Architecture and solver parameters live in [config/default_config.py](config/default_config.py). Testing and evaluation require matching trained checkpoints (not bundled here); load trusted checkpoints only.

### Performance Profiling

From the `py/` directory:

```bash
python perf.py --model egenet --runs 30
```

The profiler uses the GTSRB configuration and loads the matching saved configuration and trained checkpoint (see [py/perf.py](py/perf.py) and [modules/performance.py](modules/performance.py)).

## Repository Navigation

| Path | Description |
| --- | --- |
| [assets/](assets/) | Original implementation-grounded architecture diagram (`egenet-architecture.png`) and repository social preview (`social-preview.png`) |
| [config/](config/) | Architecture defaults ([config/default_config.py](config/default_config.py)), class mappings ([config/map_classes.py](config/map_classes.py)), and profiler hooks ([config/hooks.py](config/hooks.py)) |
| [modules/](modules/) | Core PyTorch `EGENet` model (`model.py`), `EGEBlock`/`ADDSBC` (`block.py`), datasets, metrics, training utilities, and profiler |
| [py/](py/) | CLI scripts for training (`train.py`), testing (`test.py`), evaluation (`eval.py`), profiling (`perf.py`), real-time inference (`real_time.py`), and statistical tests (`h_test.py`, `c_interval.py`) |
| [nb/](nb/) | Original dataset preparation and exploratory notebooks |
| [setup/](setup/) | Original Conda environment specification ([setup/egenet.yml](setup/egenet.yml)) |

## Citation

If you use EGENet in your research, please cite the published *SN Computer Science* article (also available in machine-readable [CITATION.cff](CITATION.cff)):

```bibtex
@article{lopezmontiel2026egenet,
  title={Traffic Sign Classification Using Real-Time GPU-Embedded Systems},
  author={Lopez-Montiel, Miguel and Orozco-Rosas, Ulises and
          S{\'a}nchez-Adame, Mois{\'e}s and Montiel, Oscar and
          Picos, Kenia and Tapia, Juan J.},
  journal={SN Computer Science},
  volume={7},
  number={1},
  pages={12},
  year={2026},
  publisher={Springer Nature},
  doi={10.1007/s42979-025-04634-6}
}
```

## Licensing & Rights Status

**Software code:** No explicit open-source software license is currently included in this repository. Until a formal license is adopted by the authors, all software rights remain reserved by the authors; this repository is provided as a public research reference only and should not be assumed to carry open-source redistribution permissions.

**Published article:** The published journal article and publisher-typeset figures in *SN Computer Science* (`DOI: 10.1007/s42979-025-04634-6`) are governed separately by Springer Nature's publication and copyright terms. The architecture diagram in [assets/egenet-architecture.png](assets/egenet-architecture.png) is an original diagram created directly from this repository's source code.
