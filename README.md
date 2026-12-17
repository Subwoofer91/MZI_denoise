# 方向三 · 多光路理想圆环监督

本阶段以 **10 帧**作为单次输入，改用四级 U-Net 与逐像素时序加权。通道数为 32、64、96、128，完整模型有 1,201,736 个参数。监督目标改为按光路和晶体状态分别拟合的理想圆环，尝试约束内圈及扇区频谱。这里选择从头训练、关闭输出径向投影的 `local_ideal_inner_fft_guard_no_radial` 方案，保留实际启用的四阶段。

训练与验证使用编号 7、8、13、14、19、20 的局部噪声录像，测试使用 13、14。每段按 60 帧步长提取 9 个窗口。这个阶段的光路划分、参考图构造、模型宽度和训练策略与最终单光路实验均有差别。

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

按 [data_local_ideal.yaml](configs/data_local_ideal.yaml) 准备视频和参考图。对四个光路的两种状态分别运行拟合，以下仅演示其中一张。`--s-reference` 的单位为 px²/级，示例值应替换为对应光路的标定值。

```bash
python -m mzdenoise.targets.fit_ideal_target --image derived/real/setup_01/setup_01_1_clean_target.png --s-reference 15000 --device cpu
```

保留默认输出文件名，八份 `*_ideal_params.csv` 就绪后执行以下命令。归档新增的汇总工具检查拟合图路径，将参数合并到 `data/derived/real/ideal_targets.csv`，遇到已有目标表会停止。

```bash
python collect_ideal_targets.py --datasets-root data
python -m mzdenoise.data.real_manifest --config configs/data_local_ideal.yaml
python -m mzdenoise.training.cli --config configs/training.yaml --device cuda
```
