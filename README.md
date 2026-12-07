# 波形收发协同设计

研究在给定发射约束、接收能力和信道观测条件下，收发协同设计是否有可复现的收益，以及这种收益能否由低维算子表示并通过 Hypernetwork 实现自适应。

[研究路线与阶段退出条件](docs/research-roadmap.md)记录 A–F 的核心问题、E4 参照、各阶段所需证据及验收记录格式。[首轮实验协议与验收记录](docs/experiment-protocol.md)给出理论自检和独立瑞利场景的结果。[双主发射模态实验](docs/structured-experiment-protocol.md)记录后续结构信道验证、Hypernetwork 训练和工程评估。

## 运行环境

在 WSL Ubuntu 中使用 Pixi 安装锁定的依赖并运行示例。

```bash
pixi install --locked
pixi run --locked smoke
```

示例在合成波形上训练小型 1D CNN，用于验证 PyTorch 能完成训练和验证流程。研究实验的验收依据在阶段路线中定义。
