# NTN 时域波形收发协同设计

本项目研究非地面网络（NTN）时变信道下的时域波形收发协同设计。从多符号 CP-OFDM 链路出发，在相同资源与观测条件下比较不同发射约束和接收能力下的协同设计收益，再检验低维算子表示及 Hypernetwork 自适应。

- [NTN 实验路线与验收](docs/ntn-experiment-roadmap.md)列出 P0 时域链路与配对比较、P1 算子结构与低维性能、P2 Hypernetwork 与在线优化对照，随实验记录各项验收状态。
- [研究路线与阶段退出条件](docs/research-roadmap.md)保留 A–F 研究问题、E4 参照、指标定义与验收记录格式。
- [归档 · 窄带 MIMO 先导实验](docs/narrowband-mimo-archive.md)汇总此前独立瑞利和双主发射模态实验的协议、复现命令与原始结果。归档结论适用于各自的窄带模型，NTN 时域实验采用独立的验收记录。

## 运行环境

NTN 链路的原项目访问、OpenNTN CPU 环境和验证命令见 [WSL NTN 环境](docs/ntn-environment.md)。

在 WSL Ubuntu 中使用 Pixi 安装锁定的依赖并运行示例。

```bash
pixi install --locked
pixi run --locked smoke
```

示例在合成波形上训练小型 1D CNN，用于验证 PyTorch 能完成训练和验证流程。NTN 研究实验的验收依据见 [NTN 实验路线与验收](docs/ntn-experiment-roadmap.md)。
