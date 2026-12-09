# NTN 时域波形收发协同设计

本项目研究非地面网络（NTN）时变信道下的时域波形收发协同设计。从多符号 CP-OFDM 链路出发，在相同资源与观测条件下比较不同发射约束和接收能力下的协同设计收益，再检验低维算子表示及 Hypernetwork 自适应。

- [NTN V4 收尾结果](research/v4/completion.md)：24 个原生 CH6 的 T8 复验、收发低维压缩负结果及独立证据。
- [NTN V3 研究结果](research/current_findings.md)汇总 CSI 老化、因果同步、原生 T4/T5 复验、最强固定波形对照和独立数值审计。原始矩阵和复现脚本见 [NTN V3 Release](https://github.com/youxiuandwonder/DL_waveformdesign/releases/tag/ntn-v3)。
- [NTN V2 实验验收与复现](docs/ntn_v2/results.md)汇总动态信道、传统同步、同资源发射扫描、E4 数值参照、独立复验和反馈老化对照。
- [归档 · NTN exploratory v1](docs/ntn_v2/v1-archive.md)保留原 P0–P2 的时域链路、低维字典、Hypernetwork、冻结权重及通过和未通过结果。
- [研究路线与阶段退出条件](docs/research-roadmap.md)保留 A–F 研究问题、E4 参照、指标定义与验收记录格式。
- [归档 · 窄带 MIMO 先导实验](docs/narrowband-mimo-archive.md)汇总此前独立瑞利和双主发射模态实验的协议、复现命令与原始结果。归档结论适用于各自的窄带模型，NTN 时域实验采用独立的验收记录。

## 运行环境

NTN 链路的原项目访问、OpenNTN CPU 环境和验证命令见 [WSL NTN 环境](docs/ntn-environment.md)。

在 WSL Ubuntu 中使用 Pixi 安装锁定的依赖并运行示例。

```bash
pixi install --locked
pixi run --locked smoke
```

示例在合成波形上训练小型 1D CNN，用于验证 PyTorch 能完成训练和验证流程。V2 实验命令及各阶段退出判定见 [NTN V2 实验验收与复现](docs/ntn_v2/results.md)。
