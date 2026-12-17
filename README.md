# MZI_denoise · 单光路粒子溶液干涉图去噪

[![CPU checks](https://github.com/Subwoofer91/MZI_denoise/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Subwoofer91/MZI_denoise/actions/workflows/ci.yml)

从马赫–曾德尔干涉仪（MZI）同一段录像中取连续 **10 帧灰度图**，用时序融合 U-Net 恢复一张圆环干涉图。输出图像可继续用于圆心定位和圆环平方半径斜率 $S$ 的测量。网络只接收视频帧，无需提供晶体状态、浓度、圆心或参考图。

主分支对应 2026-09-19 的单光路实验 `run_0001_particle_solution_4060`。随后对 88 段另录视频的评估使用了 **全局第 26 轮（D 阶段第 5 轮）** 的 `after_ramp_best` 权重，仓库默认加载这一份。模型有 519,160 个可训练参数。

[复现指南](docs/reproduce.md) · [模型与训练方法](docs/method.md) · [代码审查与适用范围](docs/review.md) · [实验记录](reference/experiment.json) · [最终权重](reference/particle_D_hard_polish_after_ramp_best.pt)

## 快速开始

使用 Python 3.10。在已装好 PyTorch 2.5.1 的环境中，可跳过下方安装 CPU 版 PyTorch 的命令。[CUDA 12.4 安装与本地数据准备](docs/reproduce.md)另有说明。

```bash
git clone --single-branch --branch main https://github.com/Subwoofer91/MZI_denoise.git
cd MZI_denoise
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python mzi.py verify
python mzi.py demo --device cpu
```

| 命令 | 能验证什么 |
| --- | --- |
| `verify` | 文件校验和、权重结构、220 个窗口、26 轮调度和抽样顺序、各阶段选模、另录视频统计 |
| `demo` | 从拟合模板合成带噪序列，加载发布权重，按原始分辨率推理。输出见 `runs/demo_0001/` |
| `smoke`（可选，手动运行） | 临时生成小视频，经过数据读取、四阶段训练、权重交接、保存和重新加载，在 CPU 上检查完整流程 |

对自己的视频运行单窗推理。起始帧从 1 开始，默认取第 1 至 10 帧，输出目录须为新目录。

```bash
python mzi.py infer --video /path/to/video.mp4 --start 1 --output-dir runs/example
```

`pred.png` 是预测，`window_mean.png` 是同窗均值，`info.json` 记录运行信息。训练分辨率为宽 1440、高 1080。程序保留原始像素尺度，改变光路、视场或像素尺寸都可能影响恢复结果。

## 训练和评估

```mermaid
flowchart LR
    V["同一录像的 10 帧"] --> E["逐帧共享编码器"]
    E --> H["F1、F2 时序均值与残差"]
    E --> L["F3、F4 逐像素加权融合"]
    H --> D["跳连解码器"]
    L --> D
    D --> P["单通道预测图"]
    P --> O["训练损失 / 评估指标"]
    T["两段参考录像分别拟合圆环模板"] --> O
```

- 22 段录像来自同一光路。编号 1、2 是两种参考状态，3 至 22 对应十级粒子溶液浓度。奇数和偶数区分无晶体与有晶体，每次输入只取一段录像。
- 每段按时间划分为 7 个训练窗口、2 个验证窗口、1 个测试窗口。四阶段依次引入低频非径向残差、全局与扇区周期性、内圈周期性和目标频带损失。[训练配置](configs/train_particle_solution_4060.yaml)和[逐轮日志](reference/results/training.csv)可互相核对。
- 原始录像保留在本地。仓库包含两张**参数化拟合图**、环位置、窗口清单、录像 SHA-256 和脱敏指标。没有原始录像也能复算公开统计、推理和运行合成训练检查。重训原实验及重算实测指标需要相应录像。

### 同一录像的留出窗口

第 26 轮模型在 [44 个验证窗口](reference/results/val.csv)上的 MAE 为 0.220279，在 [22 个测试窗口](reference/results/test.csv)上为 0.238812，对应的 10 帧均值基线分别为 0.428328 和 0.436040。两个集合都来自训练所用的同一批录像。

### 另录的 88 段视频

每段录像分别汇总模型输出和同窗均值，再与对应的拟合模板评分，最后对视频等权平均。下表包括 8 段参考状态和 80 段粒子溶液录像。箭头表示指标的优选方向，改善数按严格优于基线计。[逐视频数据](reference/results/test1.csv)

| 指标 | 同窗均值 | 模型 | 改善视频数 |
| --- | ---: | ---: | ---: |
| 像素 MAE ↓ | 0.435567 | 0.333892 | 88 / 88 |
| SSIM ↑ | 0.010002 | 0.083779 | 77 / 88 |
| $S$ 相对绝对误差 ↓ | 0.040432 | 0.018415 | 64 / 88 |
| 目标频带 FFT 误差 ↓ | 0.091082 | 0.085062 | 43 / 88 |

**有晶体时，44 段录像的 FFT 误差均高于基线**，均值从 0.106849 升至 0.129514。无晶体组则从 0.075315 降至 0.040609。图像 MAE 和 $S$ 的改善不能保证频谱形状也改善。

所有指标都相对于同一光路的两张拟合模板。训练集与内部留出集共享录像来源，参考模板拟合还用到了两段参考录像的完整时序。这些结果只能说明与模板的一致性，跨光路泛化和折射率测量精度需要单独验证。详见[审查记录](docs/review.md)。

## 代码入口

| 位置 | 内容 |
| --- | --- |
| [mzi.py](mzi.py) | 统一命令行入口，`python mzi.py --help` 列出子命令 |
| [data](src/mzdenoise/data) · [targets](src/mzdenoise/targets) · [datasets](src/mzdenoise/datasets) | 数据准备、圆环拟合、窗口切分和带权采样 |
| [models](src/mzdenoise/models) · [training](src/mzdenoise/training) | 网络、训练循环、阶段权重和选模 |
| [physics](src/mzdenoise/physics) · [intervention](src/mzdenoise/intervention) | 平方半径域特征、圆心和斜率估计 |
| [evaluation](src/mzdenoise/evaluation) · [verify.py](src/mzdenoise/verify.py) | 逐窗和逐视频评估、复现校验 |
| [reference](reference) · [tests](tests) | 固定实验材料与可独立运行的回归测试 |

## 历史研究方向

三个归档分支分别保存改变数据来源、时序模型或研究目标的方案。每个分支都有独立说明和 CPU 自检，同一路线的参数调整合并在对应方案中。归档只提供筛选后的代码与配置，历史权重和录制数据保留在本地。

| 分支 | 输入 | 研究方向 |
| --- | ---: | --- |
| [archive/01-hybrid-convlstm](https://github.com/Subwoofer91/MZI_denoise/tree/archive/01-hybrid-convlstm) | 100 帧 | 合成预训练，再用实拍录像迁移，五级 U-Net + ConvLSTM |
| [archive/02-real-convlstm](https://github.com/Subwoofer91/MZI_denoise/tree/archive/02-real-convlstm) | 50 帧 | 只用实拍录像训练，分阶段加入 FFT 与斜率约束 |
| [archive/03-multipath-ideal](https://github.com/Subwoofer91/MZI_denoise/tree/archive/03-multipath-ideal) | 10 帧 | 按光路划分训练和验证，以理想圆环作目标，四级加权融合 |
| `main` | 10 帧 | 固定光路，针对粒子溶液浓度安排课程训练，附最终权重和结果 |
