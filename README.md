# 方向一 · 合成预训练与实拍迁移

五级 U-Net 在各尺度用 ConvLSTM 汇聚 **100 帧**。通道数为 32、64、128、256、512，完整模型有 62,209,953 个参数。前半段 `phase_A`、`phase_B`、`phase_C` 使用合成数据，后半段 `R1` 至 `R4` 在实拍数据上迁移，`R3` 分组解冻不同尺度。配置面向多卡长序列训练。

完整历史方案另需 `manifests/synthetic_train_val.csv` 及它引用的合成视频、目标和缓存。字段约定见 [data_synthetic.yaml](configs/data_synthetic.yaml)。归档没有当时的模拟器状态或合成数据，无法逐样本恢复原合成预训练。

## 归档范围

[主分支的最终单光路实验](https://github.com/Subwoofer91/MZI_denoise/tree/main)附带最终模型和评估。此分支保留一条独立的历史研究路线，以便查阅架构、数据组织和训练方法。源码已整理为相对路径，合并同一方案的配置。分支不含原始录像、原始 Git 历史、旧权重或本机运行产物。

## 无录像检查

建议使用 Python 3.10。已有 PyTorch 2.5.1 时直接安装其余依赖。下面在仓库根目录执行。

```bash
python -m pip install -r requirements.txt
python archive_check.py
```

自检加载[训练配置](configs/training.yaml)，展开阶段，构建全通道模型并统计参数，再缩小通道数，用 32×32 合成帧做一次 CPU 前向。已核验以上步骤和训练入口的参数解析。归档没有重新完成原分辨率训练，无法据此推断历史指标或显存需求。主分支的 D 权重与该架构不兼容。

## 历史数据约定

以下命令只适用于持有相应历史数据的情况。先在 PowerShell 执行 `$env:PYTHONPATH="src"`，在 Bash 执行 `export PYTHONPATH=src`。数据默认在 `data/`，生成的清单在仓库根目录的 `manifests/`，运行产物在 `runs/`。

- `setup_01`、`setup_02` 用于训练，`setup_03` 用于验证，`setup_04_test` 用于测试。
- 每段录像位于 `data/raw/real/<setup>/<编号>/<编号>.mp4`。参考图位于 `data/derived/real/<setup>/<setup>_<状态>_clean_target.png`，状态为 1 和 2。
- 若从参考录像生成历史伪干净图，可先运行 `python src/mzdenoise/pseudo-clean_target_generator/pseudo_clean_target_generator.py --help` 查看帧筛选与融合参数。原参数和原录像会影响后续数值。

按 [data_real.yaml](configs/data_real.yaml) 准备各光路所需的视频与参考图，再预计算物理量、生成清单并启动训练。

```bash
python -m mzdenoise.targets.precompute_real_targets --config configs/data_real.yaml
python -m mzdenoise.data.real_manifest --config configs/data_real.yaml
python -m mzdenoise.training.cli --config configs/training.yaml --device cuda
```

历史训练使用多卡配置。上面的命令说明单进程入口，原始长序列的显存开销较高。
