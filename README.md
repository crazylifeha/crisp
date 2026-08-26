<div align="center">
    
# [ECCV 2026] CRISP

Calibration-Aware Visual State Space Duality for Remote Sensing Semantic Segmentation

[![arXiv Paper](https://img.shields.io/badge/arXiv-2608.23746-B31B1B)](https://arxiv.org/abs/2608.23746)
[![Conference](https://img.shields.io/badge/Conference-ECCV%202026-orange)](https://eccv.ecva.net/)

![framework](figures/framework.jpg)

</div>

## Poster

- ECCV 2026
![poster](figures/poster.png)

CRISP is a remote-sensing semantic segmentation model. This repository contains the CRISP implementation and released experiment configs. Training and evaluation are built on the standard MMSegmentation workflow.

## Contents

- `crisp/`: model code, data transforms, and mmseg registration modules
- `configs/`: released configs for Potsdam, Vaihingen, and LoveDA
- `requirements.txt`: Python dependencies used by CRISP

This repository does not include datasets, pretrained weights, or private experiment outputs.

## Installation

Prepare a working deep learning environment first. The environment should include:

- PyTorch with CUDA support
- the MMSegmentation training stack
- Mamba-related CUDA packages such as `mamba-ssm` and `causal-conv1d`

Our code has been verified and tested under the following environment:
- **CUDA**: 12.6
- **PyTorch**: 2.7.1
- **TorchVision**: 0.22.1
- **MMCV**: 2.1.0
- **MMEngine**: 0.10.7
- **MMSegmentation**: 1.2.2
- **mamba-ssm**: 2.2.5
- **causal-conv1d**: 1.5.2

Example:

```bash
conda activate mamba
pip install -U openmim
pip install -r requirements.txt
```

If PyTorch is not installed yet, install the build that matches your CUDA version first:

```text
https://pytorch.org/get-started/locally/
```

`mamba-ssm` and `causal-conv1d` are sensitive to the exact PyTorch and CUDA versions. If installing them from `requirements.txt` fails, install matching wheels from their upstream projects.

`requirements.txt` does not install PyTorch or TorchVision. Install them separately so the CUDA build matches your machine.

## Dataset Preparation

The released configs read dataset roots from environment variables:

| Dataset | Environment variable | Default path |
| --- | --- | --- |
| Potsdam | `POTSDAM_ROOT` | `data/potsdam` |
| Vaihingen | `VAIHINGEN_ROOT` | `data/vaihingen` |
| LoveDA | `LOVEDA_ROOT` | `data/loveda` |

All three datasets should follow the mmseg-style directory layout:

```text
<dataset_root>/
|-- img_dir/
|   |-- train/
|   `-- val/
`-- ann_dir/
    |-- train/
    `-- val/
```

Directory meanings:

- `img_dir/train`: training images
- `ann_dir/train`: training labels
- `img_dir/val`: validation images
- `ann_dir/val`: validation labels

For example, Potsdam can be organized as:

```text
data/potsdam/
|-- img_dir/
|   |-- train/
|   `-- val/
`-- ann_dir/
    |-- train/
    `-- val/
```

Vaihingen and LoveDA use the same layout with different dataset roots.

## Training

Run training from the repository root. The configs register CRISP through `custom_imports`, so no extra launcher script is required.

Potsdam:

```bash
cd /path/to/crisp-opensource
CRISP_ROOT=$PWD \
POTSDAM_ROOT=/path/to/potsdam \
mim train mmsegmentation configs/potsdam/crisp_potsdam_80k.py
```

Vaihingen:

```bash
cd /path/to/crisp-opensource
CRISP_ROOT=$PWD \
VAIHINGEN_ROOT=/path/to/vaihingen \
mim train mmsegmentation configs/vaihingen/crisp_vaihingen_80k.py
```

LoveDA:

```bash
cd /path/to/crisp-opensource
CRISP_ROOT=$PWD \
LOVEDA_ROOT=/path/to/loveda \
mim train mmsegmentation configs/loveda/crisp_loveda_80k.py
```

If you cloned MMSegmentation locally, you can also call its training entry directly:

```bash
CRISP_ROOT=$PWD python /path/to/mmsegmentation/tools/train.py configs/potsdam/crisp_potsdam_80k.py
```

Standard mmseg options are still available, including:

- `--work-dir`
- `--resume`
- `--cfg-options`
- distributed training arguments

## Released Configs

| Dataset | Config |
| --- | --- |
| Potsdam | `configs/potsdam/crisp_potsdam_80k.py` |
| Vaihingen | `configs/vaihingen/crisp_vaihingen_80k.py` |
| LoveDA | `configs/loveda/crisp_loveda_80k.py` |

All released configs train from scratch:

- `load_from = None`
- no machine-specific absolute paths
- model type is `CRISPSegmentor`

## PyTorch 2.6+

Starting from PyTorch 2.6, `torch.load` uses `weights_only=True` by default. This may affect loading mmengine checkpoints that contain non-tensor objects such as `HistoryBuffer`.

If checkpoint loading fails during resume, set:

```bash
export TORCH_LOAD_WEIGHTS_ONLY=0
```

or use a lower PyTorch version.

## License

This repository is released under the [MIT License](./LICENSE). No pretrained weights are included.
