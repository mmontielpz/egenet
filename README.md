# EGENet

**Efficient GPU-Embedded Network for Real-Time Traffic Sign Classification**

[![Paper](https://img.shields.io/badge/Springer-SN%20Computer%20Science-006699)](https://doi.org/10.1007/s42979-025-04634-6)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)

[Miguel Lopez-Montiel](https://github.com/mmontielpz), Ulises Orozco-Rosas, Moisés Sánchez-Adame, Oscar Montiel, Kenia Picos, Juan J. Tapia

**SN Computer Science**, volume 7, article 12 (2026). Published online December 18, 2025.

[Paper](https://link.springer.com/article/10.1007/s42979-025-04634-6) · [DOI](https://doi.org/10.1007/s42979-025-04634-6) · [LISAC Dataset](https://www.kaggle.com/datasets/mmontiel/lisac-traffic-sign-classification-dataset)

## Overview

EGENet is a lightweight convolutional neural network designed for traffic sign classification on resource-constrained GPU platforms. It balances classification accuracy, inference speed and computational complexity for edge AI and intelligent transportation research.

## Research contributions

- **EGENet:** scalable CNN architecture designed for embedded GPU inference.
- **ADDSC (Asymmetric Depth Dilated Separable Convolution):** combines asymmetric depthwise filtering, dilation and pointwise convolution to capture spatial context efficiently.
- **EBlock (Efficient Block):** non-residual building block incorporating ADDSC for lightweight feature extraction.
- **Embedded evaluation methodology:** jointly evaluates accuracy, inference throughput and deployment feasibility on constrained GPU devices.

The architecture uses repeated efficient blocks, average pooling and a fully connected classification head. See [modules/model.py](modules/model.py), [modules/block.py](modules/block.py) and [config/default_config.py](config/default_config.py).

## Research results

The published study reports the following GTSRB results (Table 8 in the supplied manuscript). Throughput refers to model inference under the study's benchmark conditions.

| Configuration | Input resolution | Accuracy | RTX 2080 | Jetson AGX Xavier | Jetson Nano |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 28 × 28 | 89.87% | 1,897 FPS | 594 FPS | 262 FPS |
| Small | 112 × 112 | 98.90% | 948 FPS | 295 FPS | 126 FPS |
| Medium | 224 × 224 | 99.58% | 766 FPS | 253 FPS | 90 FPS |

The paper also reports 98.18% accuracy on LISAC. See the [published article](https://doi.org/10.1007/s42979-025-04634-6) for experimental protocols, statistical comparisons and evaluation details.

## Getting started

The original Conda environment is provided in [setup/egenet.yml](setup/egenet.yml), with Python 3.8.17, PyTorch 1.11.0 and CUDA 11.3 PyTorch wheels.

```bash
git clone https://github.com/mmontielpz/egenet.git
cd egenet
conda env create -f setup/egenet.yml
conda activate egenet
```

The environment export contains Linux x86-64 package pins and a machine-specific prefix; remove the prefix if necessary and configure the appropriate PyTorch wheel index. Jetson platforms require compatible platform-specific PyTorch builds.

### Datasets

- [GTSRB](https://benchmark.ini.rub.de/): German Traffic Sign Recognition Benchmark (43 classes).
- [LISAC](https://www.kaggle.com/datasets/mmontiel/lisac-traffic-sign-classification-dataset): classification-oriented derivative of the LISA dataset (15 classes).

Prepare datasets under `data/gtsrb/` or `data/lisaC/`. Each dataset directory requires semicolon-delimited `gt_train.csv`, `gt_valid.csv` and `gt_test.csv` files containing `filename` and `label` columns, with image paths relative to the dataset directory. Evaluation also uses `gt_dataset.csv`.

Dataset preparation notebooks are available in [nb/](nb/).

### Training and evaluation

The scripts use CUDA by default. Run from the `py/` directory because the original path helpers resolve paths relative to its parent.

```bash
mkdir -p train results
cd py
python train.py --dataset_name gtsrb --num_epochs 100
python test.py --dataset_name gtsrb
python eval.py --dataset_name gtsrb
```

Use `lisaC` for LISAC. Model and training settings are defined in [config/default_config.py](config/default_config.py). Testing and evaluation require the matching training artifacts and checkpoint; use trusted checkpoints only.

### Performance profiling

From the same directory:

```bash
python perf.py --model egenet --runs 30
```

The profiler uses GTSRB configuration and loads the matching saved model configuration and trained checkpoint. See [py/perf.py](py/perf.py) and [modules/performance.py](modules/performance.py).

## Repository structure

| Path | Contents |
| --- | --- |
| [config/](config/) | Model settings, class mappings and hooks |
| [modules/](modules/) | Architecture, data loading, training, metrics and profiling |
| [py/](py/) | Training, testing, evaluation and statistical analysis scripts |
| [nb/](nb/) | Dataset preparation and research notebooks |
| [setup/](setup/) | Original environment specification |

## Citation

If you use EGENet in your research, please cite:

```bibtex
@article{lopezmontiel2026egenet,
  title={Traffic Sign Classification Using Real-Time GPU-Embedded Systems},
  author={Lopez-Montiel, Miguel and Orozco-Rosas, Ulises and
          S{\'a}nchez-Adame, Mois{\'e}s and Montiel, Oscar and
          Picos, Kenia and Tapia, Juan J.},
  journal={SN Computer Science},
  volume={7},
  pages={12},
  year={2026},
  doi={10.1007/s42979-025-04634-6}
}
```

## License

No explicit software license is currently included in this repository. Publication rights are governed by the publisher's terms.
