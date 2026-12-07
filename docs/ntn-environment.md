# WSL 中的 NTN 时域环境

主项目的 Pixi 环境负责 NumPy 波形处理、矩阵及学习实验。原 `waveformDesign` 提供 CP-OFDM、加窗、接收分析和 OpenNTN 封装，从有权访问的独立检出目录加载。主项目通过子进程使用原项目的 `openntn21` Pixi 环境，该环境的锁文件固定 OpenNTN 2.1.0、Sionna 2.0.1 和 CPU PyTorch 2.9.1。

已有原项目检出时，确认其版本为 `ab6adf60809e98d3a1127de1934c6933075bff45`。需重新检出时，可使用具有原仓库访问权限的 GitHub 身份。

```bash
git clone --filter=blob:none --no-checkout https://github.com/youxiuandwonder/waveformDesign.git ~/waveformDesign-ntn-source
git -C ~/waveformDesign-ntn-source checkout --detach ab6adf60809e98d3a1127de1934c6933075bff45
```

然后在 WSL 执行以下命令。`WAVEFORM_DESIGN_ROOT` 指向有 `src` 和锁文件的源项目根。也可使用以该提交提取的外部源码快照，根目录附 `source-revision.txt` 记录固定版本。默认查找 `~/waveformDesign-ntn-source`。

```bash
export WAVEFORM_DESIGN_ROOT="$HOME/waveformDesign-ntn-source"
pixi install --manifest-path "$WAVEFORM_DESIGN_ROOT/pixi.toml" --locked -e openntn21
cd ~/waveform-ml
pixi install --locked
pixi run --locked ntn-matrix-check
pixi run --locked ntn-link-check
```

默认使用原项目环境中的 OpenNTN Python。独立安装的同版本环境可通过 `OPENNTN_PYTHON` 指定。链路记录 OpenNTN 和 Sionna 版本、TDL 实现与配置哈希、离散时延界及连续路径时延。采样窗口以首径为时间原点。噪声以每个复时域采样的协方差为基准，经过分析器和均衡器后的协方差单独记录。

链路验收把原项目的有效矩阵、单位脉冲时域探测和显式带符号时延矩阵乘积三者交叉核对。覆盖恒等信道、CP 足长的静态多径、CP 溢出的静态多径及真实 OpenNTN TDL-B，分别运行 CP-OFDM 和加窗 OFDM。八项误差中的最大确定性差异为 \(6.65\times10^{-16}\)。

初次 8,192 次噪声抽样对 60 维协方差的相对 Frobenius 误差约为 8.3%–8.7%，略高于预设的 8% 容差。复验沿用该容差并增至 32,768 次抽样，八个场景与波形组合的最大误差降至 4.36%。[链路验收数据](../results/ntn-link-validation.json)
