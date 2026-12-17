# 复现指南

[返回首页](../README.md) · [方法细节](method.md) · [代码审查](review.md)

按持有的数据选择目标，所有命令都在仓库根目录运行。`python mzi.py <子命令> --help` 可查看对应参数。

| 要做的事 | 所需材料 | 入口 |
| --- | --- | --- |
| 验证权重、训练计划、选模和历史统计 | 仅本仓库 | `verify` |
| 运行完整分辨率推理和小型训练检查 | 仅本仓库 | `demo` 和 `smoke` |
| 给新视频去噪 | 任意可解码的连续 10 帧 | `infer` |
| 重训并评估内部验证集和测试集 | 原始 `new/` 下的 22 段录像 | `prepare`、`train`、`evaluate` |
| 重算另录的 88 段录像 | 原始 `test1/`，可直接用发布的拟合模板 | `evaluate --split test1` |

## 1. 环境

本地复核使用 Windows、Python 3.10.21、PyTorch 2.5.1+cu124、CUDA 12.4、RTX 4060。NumPy、Pillow、OpenCV 和 PyYAML 的版本见 [requirements-verified.txt](../requirements-verified.txt) 及其引用的 [requirements.txt](../requirements.txt)。CPU 使用 FP32，原始 CUDA 评估使用 BF16 自动混合精度。

以下两条 PyTorch 安装命令根据设备选择一条。现有环境已经配好匹配的 PyTorch 时可跳过。

```bash
# CPU
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
# CUDA 12.4
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

```bash
python -m pip install -r requirements.txt
python -c "import torch, cv2, sys; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.is_available(), cv2.__version__)"
python mzi.py verify
```

需要精确匹配本机应用库时，用 `python -m pip install -r requirements-verified.txt` 替换通用依赖安装命令。已有 Conda 环境可直接用 `conda run -n ai-lab python mzi.py verify` 等价执行，无需另装包到 base。

**不需要下载外部权重。** Git 仓库直接包含约 2 MiB 的 [D 阶段权重](../reference/particle_D_hard_polish_after_ramp_best.pt)。发布包仅有 `model`、`epoch`、`phase`，原检查点还包含训练配置等本机信息，两者文件哈希不同。`verify` 对照 [SHA256SUMS](../reference/SHA256SUMS) 检查文件、严格加载模型，用日志重新推算每轮学习率、损失权重和各阶段选模，还对 4,004 个抽样结果的样本 ID 序列计算摘要。成功时最后一行是 `PASS: requested reference checks`。

## 2. 不依赖实拍数据的试运行

```bash
python mzi.py demo --state 1 --device cpu --output-dir runs/example-demo
```

`demo` 使用固定种子，在指定状态的拟合图上添加亮度变化、局部遮蔽和随机噪声。生成 `synthetic_frame.png`、`window_mean.png`、`pred.png`、`ideal.png` 与 `info.json`。输出张量尺寸应为 `[1,1,1080,1440]`。样例仅用于检查代码和权重。

如需手动检查训练流程，运行 `python mzi.py smoke`。它用 OpenCV 的 MP4V 编码器生成 4 段 128×96 的测试录像。保留完整网络通道数，缩短数据和训练日程，并相应调整物理尺度。每阶段跑 1 轮，检查阶段交接和重新加载。默认退出时自动清理临时文件，用 `--output-dir runs/smoke` 可以保留它们。

运行开发检查可用以下命令。

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

## 3. 本地录像及目标拟合

以下示例假设把原始素材保存在仓库外的 `../recordings`，可替换为实际路径。编号不补零。`test1` 可单独评估。

```text
../recordings/
├── new/
│   ├── 1/1.mp4
│   ├── 2/2.mp4
│   ├── ...
│   └── 22/22.mp4
└── test1/
    ├── n1/1/1.mp4 ... n1/22/22.mp4
    ├── n2/1/1.mp4 ... n2/22/22.mp4
    ├── n3/1/1.mp4 ... n3/22/22.mp4
    └── n4/1/1.mp4 ... n4/22/22.mp4
```

在处理原实验数据前，按手头的录像选择核对选项。录像校验表[只含相对路径与 SHA-256](../reference/recordings.sha256)。换成自行采集的录像后，与原数据的哈希和精确数值核验自然无法通过。

```bash
python mzi.py verify --source ../recordings/new --test-root ../recordings/test1
```

默认数据根目录与输出根目录分别为仓库内的 `data/` 和 `runs/`，可以用 `MZI_DATASETS_ROOT`、`MZI_RUNS_ROOT` 覆盖。显式参数优先。准备程序会复制 22 段训练用录像（约 581 MB），保留输入目录。使用新的目标目录，程序遇到已存在的 `raw/`、`derived/` 或 `manifests/` 会停止。

**路径 A，固定监督目标。** 适合先重跑发布权重的验证、测试和训练。只适用于与原实验对应的光路和状态。

```bash
python mzi.py prepare --source ../recordings/new --datasets-root data --targets reference
python mzi.py verify --prepared-root data
```

**路径 B，重新拟合。** 从录像 1、2 的所有帧生成平均图，估计圆心并优化圆环参数。下例用独立目录，后续命令中将 `--datasets-root data` 改为 `--datasets-root data-fit`。

```bash
python mzi.py prepare --source ../recordings/new --datasets-root data-fit --targets fit --device cuda
python mzi.py verify --prepared-root data-fit
```

`--targets fit` 是默认选项，也可在 CPU 上运行。解码器、设备和数值库变化都可能带来微小差别。`--prepared-root` 会严格核对视频字节、参数表、极值数据、模板像素及窗口行。先用路径 A 可以隔离拟合误差。清单中的 `source_clean_target_image_path` 仅标记拟合来源，路径 A 没有平均图，训练只打开 `target_image_path` 指定的拟合图。

| 路径（相对数据根目录） | 内容 |
| --- | --- |
| `raw/real/setup_01/<编号>/<编号>.mp4` | 复制的 22 段录像，宽 1440、高 1080，每段至少 550 帧 |
| `derived/real/ideal_targets.csv` | 两种状态的斜率、相位、圆心和图像路径 |
| `derived/real/setup_01/` | 两张拟合图和各自的极值表，路径 B 还会产生平均图和拟合参数 |
| `manifests/particle_solution_train_val.csv` | 154 个训练窗口和 44 个验证窗口 |
| `manifests/particle_solution_test.csv` | 22 个内部测试窗口 |

起始帧从 1 算起，窗口均为连续 10 帧。训练取 1、61、121、181、241、301、361，验证取 421、481，测试取 541。跨集合窗口互不重叠。`prepare` 已生成两份清单。若已有对应的 `raw/`、`derived/`，可单独运行 `python mzi.py manifest --datasets-root data`。仅在确实要重建同名 CSV 时追加 `--replace`。

## 4. 用发布权重复算

输出显式指定为新目录。若省略 `--output-dir`，程序会在输出根目录下逐次编号。以下命令不需要先执行训练。

```bash
python mzi.py evaluate --split val --datasets-root data --device cuda --output-dir runs/eval-val
python mzi.py evaluate --split test --datasets-root data --device cuda --output-dir runs/eval-test
python mzi.py evaluate --split test1 --test-root ../recordings/test1 --device cuda --output-dir runs/eval-test1
python mzi.py verify --evaluation runs/eval-val --evaluation runs/eval-test --evaluation runs/eval-test1
```

每次评估产生 `metrics.csv` 和 `summary.json`，可用 `--save-images` 另外保存图片到本地。`verify --evaluation` 比较完整分割的行数、标识、基线和模型各项数值，并重算汇总。默认最大绝对误差容限为 `1e-5`，可用 `--atol` 调整。如果设备或解码器不同，请记录原因和实际误差。CPU 上禁用 AMP，CUDA 不支持 BF16 时推理可加 `--amp off`。

- `val` 和 `test` 每窗分别评分，按窗口平均。比较对象是相同 10 帧的算术均值。
- `test1` 从第 1 帧开始，步长为 10，若最后一帧尚未覆盖，再补一个右对齐窗口。537 帧取 54 窗，最后从 528 开始，与前一窗重叠 3 帧。572 帧取 58 窗，最后从 563 开始，重叠 8 帧。共 4,928 窗。
- 每段先取所有预测图的逐像素算术均值（`model`），对照为每窗输入均值图再逐像素平均（`baseline_window`）。两者分别与同一模板评分。汇总时 88 段录像等权。CSV 另列预测图中位数、同窗均值图中位数和每帧只计一次的全片均值。
- 另录评估默认使用仓库模板。若要用重新拟合的模板，显式传 `--targets-root data-fit`。只跑部分样本可加 `--groups n1 --video-ids 1 2`，子集不能与完整参考表逐行校验。

## 5. 训练与使用新权重

```bash
python mzi.py train --datasets-root data --device cuda --run-dir runs/retrain
python mzi.py evaluate --split test --datasets-root data --device cuda --checkpoint runs/retrain/checkpoints/particle_D_hard_polish_after_ramp_best.pt --output-dir runs/retrain-test
```

默认从随机初始化开始，依次训练 A、B、C、D。运行目录包含合并后的 `config.yaml`、环境和源码及输入摘要 `provenance.json`、训练清单副本 `train_val.csv`、`logs/metrics.csv`、`logs/checkpoint_summary.json`、`checkpoints/` 和本地验证样例。原始记录位于 [reference/results/training.csv](../reference/results/training.csv)。

若完成了全部 26 轮，可运行 `python mzi.py verify --sample-order runs/retrain/logs/sample_order.txt`。程序把实际抽取的 4,004 个样本 ID 与原实验配置还原出的序列按行核对 SHA-256。顺序一致只说明数据进入优化器的顺序一致。

`--init-from` 只加载模型参数，重新初始化优化器和轮数。`--phases` 接受[配置](../configs/train_particle_solution_4060.yaml)中的完整阶段名。改变起点或阶段属于新实验。原始训练启用 cuDNN benchmark，未强制确定性，即使种子和抽样序列一致，也可能发生浮点差异、早停或选模轮次变化。检查原实验结果时使用发布权重，重训结果应单独报告。

若持有原始 D 检查点，可运行 `python mzi.py verify --original-checkpoint /path/to/particle_D_hard_polish_after_ramp_best.pt`。程序核对原文件 SHA-256，并逐项比较 114 个状态张量。

## 6. 结果解释

训练日志的 `train_`、`val_` 表示每轮均值。A 到 C 阶段没有评估斜率误差和目标频带诊断，相应诊断列留空。未启用的损失分量为 0。`val_metric` 由阶段监控公式计算，不同阶段不能直接用该标量比较模型好坏。

评估 CSV 中，`mae`、`S_rel_abs`、`FFT_err` 越低越好，`ssim` 越高越好。输出是单幅恢复图，斜率估计和物理反演应另行校核。内部验证、内部测试、另录评估的采样和统计单位不同，详见[审查记录](review.md)。
