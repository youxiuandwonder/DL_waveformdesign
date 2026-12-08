# NTN exploratory v1 归档

基准提交 `6aa81fb874ed214c1f49463df91087fdbfaffbee` 与此次检查的 WSL 本地和远端 `main` 一致，工作区在开始时无未提交改动。原波形与信道上游仍固定为 `ab6adf60809e98d3a1127de1934c6933075bff45`。本次工作使用 WSL Ubuntu、Pixi 0.86.0、主环境 Python 3.12.16 / PyTorch 2.15.0 CPU 和独立的 OpenNTN 2.1.0 工作进程环境。

已有 NTN 代码、协议、JSON、冻结字典、图表和模型继续保留在原路径，可用 Git 基准提交逐字节复核。其零终端速度、幅度窗可行域与训练划分限定了结论的适用范围。P1 共享两维结构未达标及 P2 长时延失败保留原判定。更早的窄带 MIMO 特例另有归档。

- [v1 NTN 验收](../ntn-experiment-roadmap.md)
- [v1 P1 逐信道结果](../../results/ntn-operator-study.json)
- [v1 P2 冻结模型](../../results/ntn-hypernetwork.pt) · [v1 P2 结果](../../results/ntn-hypernetwork.json)
- [窄带 MIMO 先导实验](../narrowband-mimo-archive.md)
