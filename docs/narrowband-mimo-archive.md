# 归档 · 窄带 MIMO 先导实验

此前 A–F 实验使用 4 发 4 收、窄带单流 QPSK 和单位总发射功率，主要研究单接收 RF 链和阵列信道结构对收发协同收益的影响。以下判定限于各自的窄带条件。NTN 多符号时域链路、ICI/ISI 分解和等资源波形比较的证据另见 [NTN 实验路线与验收](ntn-experiment-roadmap.md)。

## 独立瑞利与低 SNR 确认

[首轮实验协议与验收记录](experiment-protocol.md)保留信道模型、种子、预设门槛及完整输出。命令在 WSL 的项目根目录运行，首轮 B 与未通过门槛的 C 以退出码 1 报告判定，B 的低 SNR 复验退出码为 0。

```bash
pixi run --locked stage-a-invariance
pixi run --locked stage-a-classical
pixi run --locked stage-b
pixi run --locked stage-b --confirm-low-snr
pixi run --locked check-stage-b
mkdir -p results
pixi run --locked stage-e4 > results/stage-e4.json
pixi run --locked stage-c
pixi run --locked check-iid-subspace
```

| 验收 | 原判定 | 实测结果 |
| --- | --- | --- |
| A · 酉不变性 | 通过 | 最大正向相对误差为 \(5.84\times10^{-16}\)，漏变换的对照误差为 1.60。[JSON](../results/stage-a-invariance.json) |
| A · 经典解 | 通过 | 六个 LMMSE 特例和六个注水特例，最坏残差为 \(1.25\times10^{-13}\)。[JSON](../results/stage-a-classical.json) |
| B · 首轮 | 未通过 | 独立瑞利单接收链下，0 dB 的 SER 改善为 0.936–1.127 个百分点，8 dB 为 0.018–0.021 个百分点，未达到主门槛。全接收链对照最大增益差为 \(2.13\times10^{-14}\)。[JSON](../results/stage-b.json) |
| B · 独立低 SNR 确认 | 在限定范围内通过 | −4 dB 的 SER 改善为 1.098–1.353 个百分点，0 dB 为 0.921–1.137 个百分点。四次重复中最小的区间下限分别为 0.934 和 0.779 个百分点。[JSON](../results/stage-b-low-snr.json) |
| E4 · 高自由度参照 | 通过 | 4,096 个留出信道和四个特例中，解析最优值与直接构造及每条接收支路的八个随机初值求解一致，最大增益误差为 \(1.24\times10^{-14}\)。[JSON](../results/stage-e4.json) · [逐信道增益](../results/stage-e4-gains.npy) |
| C · 固定低维子空间 | 未通过 | 固定 DFT、PCA、学习排序的 DFT 和自由学习基在 \(K=2\) 时保留 8.95%–18.67% 的 E4 收益。\(K=3\) 时保留 62.36%–74.52%，超出预设维数上限。\(K=4\) 对照与 E4 的最大增益误差为 \(1.24\times10^{-14}\)。[JSON](../results/stage-c.json) |
| D、E、F | 尚未启动 | 本轮 C 未达到既定维数和收益门槛。 |

B 的向量化搜索经过 512 个随机信道及六个特例的独立标量核对，最大增益误差为 \(3.56\times10^{-15}\)。九组条件 SER 蒙特卡洛核对各使用 50 万个 QPSK 符号。在独立瑞利 0 dB 主测试点，局部交替基线相对联合穷举的 SER 差为 3.77–3.94 个百分点，局部方法依赖初值。[交叉验证 JSON](../results/check-stage-b.json) · [首轮验收记录](experiment-protocol.md)

总体积分给出的固定子空间收益保留率在 −4 dB 下为 \(K=2\) 的 13.4% 和 \(K=3\) 的 65.3%，在 0 dB 下分别为 15.1% 和 72.9%。在独立瑞利模型中，固定子空间与测试信道独立时，该总体性能由维数决定。[积分结果](../results/check-iid-subspace.json)

## 双主发射模态及工程评估

[双主发射模态实验协议](structured-experiment-protocol.md)保留结构信道设定、数据划分、Hypernetwork 训练和工程预算。E 生成训练权重，F 加载冻结权重。

```bash
pixi install --locked
pixi run --locked stage-bcd-structured
pixi run --locked stage-e
pixi run --locked stage-f
pixi run --locked compare-k2-teacher
```

| 验收 | 原判定 | 实测结果 |
| --- | --- | --- |
| A · 理论自检 | 沿用已通过的验收 | 复线性模型及同一数值基础通过酉不变性与经典解复核。[首轮验收记录](experiment-protocol.md) |
| B · 结构场景复验 | 通过 | −4 dB 的 SER 改善为 0.523–0.679 个百分点，0 dB 为 0.304–0.403 个百分点。各组中最小的配对区间下限分别为 0.416 和 0.238 个百分点。[实验结果](../results/stage-bcd-structured.json) |
| C · 两维表示 | 通过 | DFT 和 PCA 在双主模态信道保留 E4 收益的 91.37%–93.05%。一维方案未达到门槛。[实验结果](../results/stage-bcd-structured.json) |
| D · 留出验证 | 通过 | 两套字典在 24 个验收组合中均通过。双主模态为 91.27%–92.51%，固定偏移为 63.35%–69.84%，变动斜率为 71.60%–76.56%，IID 压力对照为 10.88%–17.07%。[实验结果](../results/stage-bcd-structured.json) |
| E · Hypernetwork | 通过 | CPU 训练 32 轮，4,805 个参数。24 个留出组合全部通过。与同观测解析参照相比，最坏 SER 高 0.0578 个百分点，低于 0.8 个百分点门槛。含噪解调相位诊断中的最坏差距为 0.0619 个百分点。[实验结果](../results/stage-e.json) · [冻结权重](../results/stage-e-model.pt) |
| F · 独立工程评估 | 相对两种 DFT 基线通过 | 1,024 符号块中，24 个主组合全部通过。相对较强的联合 DFT 基线，平均净收益为 0.0707 比特/符号，最小为 0.0377，最小配对 95% 区间下限为 0.0311。含量化的单样本推理 p95 为 170 微秒。[实验结果](../results/stage-f.json) |

F 的 64 符号块对照中，结构信道相对联合 DFT 的平均净收益为 −0.240 比特/符号。独立瑞利信道使用 1,024 符号块时平均为 −0.0042 比特/符号。[工程评估结果](../results/stage-f.json)

在共享两维 DFT 子空间、含噪观测、量化反馈和导频预算的对照中，逐实例解析方案的单样本 p95 为 43 微秒，Hypernetwork 在同一轮计时中为 172 微秒。1,024 符号块中解析方案的平均净指标高 0.0055 比特/符号，24 个组合的均值均有利于解析方案。[解析两维对照](../results/compare-k2-teacher.json)
