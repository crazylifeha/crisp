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

CRISP 是一个面向遥感语义分割的模型实现。本仓库只包含 CRISP 相关代码和公开实验配置，训练与评测依赖 MMSegmentation 的标准流程完成。

## 主要内容

- `crisp/`：模型、数据增强和 mmseg 注册代码
- `configs/`：Potsdam、Vaihingen、LoveDA 的公开训练配置
- `requirements.txt`：运行所需的 Python 依赖

本仓库不包含数据集、预训练权重和私有实验输出。

## 环境安装

请先准备一个可用的深度学习环境。该环境需要包含：

- CUDA 版本的 PyTorch
- MMSegmentation 训练栈
- `mamba-ssm`、`causal-conv1d` 等 Mamba 相关算子

我们已在以下环境配置中对代码进行了验证与测试：
- **CUDA**: 12.6
- **PyTorch**: 2.7.1
- **TorchVision**: 0.22.1
- **MMCV**: 2.1.0
- **MMEngine**: 0.10.7
- **MMSegmentation**: 1.2.2
- **mamba-ssm**: 2.2.5
- **causal-conv1d**: 1.5.2

示例：

```bash
conda activate mamba
pip install -U openmim
pip install -r requirements.txt
```

如果环境中还没有 PyTorch，请先根据本机 CUDA 版本安装对应的 PyTorch：

```text
https://pytorch.org/get-started/locally/
```

说明：`mamba-ssm` 和 `causal-conv1d` 对 PyTorch、CUDA 版本比较敏感。如果直接通过 `requirements.txt` 安装失败，请根据对应项目提供的 wheel 单独安装。

`requirements.txt` 不负责安装 PyTorch 和 TorchVision。请先单独安装与本机 CUDA 匹配的版本。

## 数据集准备

三个公开配置默认从环境变量读取数据集路径：

| 数据集 | 环境变量 | 默认路径 |
| --- | --- | --- |
| Potsdam | `POTSDAM_ROOT` | `data/potsdam` |
| Vaihingen | `VAIHINGEN_ROOT` | `data/vaihingen` |
| LoveDA | `LOVEDA_ROOT` | `data/loveda` |

三个数据集均使用 mmseg 风格目录结构：

```text
<dataset_root>/
|-- img_dir/
|   |-- train/
|   `-- val/
`-- ann_dir/
    |-- train/
    `-- val/
```

其中：

- `img_dir/train`：训练图像
- `ann_dir/train`：训练标签
- `img_dir/val`：验证图像
- `ann_dir/val`：验证标签

例如 Potsdam：

```text
data/potsdam/
|-- img_dir/
|   |-- train/
|   `-- val/
`-- ann_dir/
    |-- train/
    `-- val/
```

Vaihingen 和 LoveDA 的目录结构相同，只需要替换数据集根目录。

## 训练

在仓库根目录运行训练命令。配置文件会通过 `custom_imports` 自动注册 CRISP 模型和数据增强，不需要额外启动脚本。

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

如果你本地单独克隆了 MMSegmentation，也可以直接调用其训练入口：

```bash
CRISP_ROOT=$PWD python /path/to/mmsegmentation/tools/train.py configs/potsdam/crisp_potsdam_80k.py
```

常用 mmseg 参数仍然可用，例如：

- `--work-dir`
- `--resume`
- `--cfg-options`
- 分布式训练参数

## 公开配置

当前仓库提供以下配置：

| 数据集 | 配置文件 |
| --- | --- |
| Potsdam | `configs/potsdam/crisp_potsdam_80k.py` |
| Vaihingen | `configs/vaihingen/crisp_vaihingen_80k.py` |
| LoveDA | `configs/loveda/crisp_loveda_80k.py` |

这些配置均为从零训练：

- `load_from = None`
- 不依赖本机绝对路径
- 模型类型为 `CRISPSegmentor`

## PyTorch 2.6 及以上版本

PyTorch 2.6 起，`torch.load` 默认启用 `weights_only=True`。

## 许可证

本仓库使用 [MIT License](./LICENSE) 发布，不包含任何预训练权重。
