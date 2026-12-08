# NTN V2 实验验收与复现

本轮在 WSL CPU 上复用了固定提交 `ab6adf60809e98d3a1127de1934c6933075bff45` 的原 CP-OFDM、加窗与 OpenNTN 工作进程。代码、配置和结果使用独立路径。原始 V1 文件和负结果仍可按基准 `6aa81fb` 复核。[NTN exploratory v1 归档](v1-archive.md) · [WSL 双环境配置](../ntn-environment.md)

| 阶段 | 实施与判定 |
| --- | --- |
| A · 信道物理审计 | 七项检查通过。OpenNTN CH5/6 在 50 m/s 的同一次 240 ms 记录上，去公共 Doppler 后 RMS 扩展分别为 246.24、243.31 Hz，0.5 相关时间分别为 0.700、0.721 ms。CH7 是单独的几何漂移合成模型。零速度频谱结果受有限 Hann 观测窗底限影响。[源机制](../../research/ntn_v2-openntn-mechanism.md) · [动态审计](a_channels.md) · [抽头数据](../../results/ntn_v2/a-channel-taps.npz) |
| B · 基线与不变性 | 四类频移处理、固定/自适应窗及 R0–R5、因果和鲁棒近似共 2,250 个配对读数。在 CH4、10 dB，导频将平均绝对 CFO 残差从 180 Hz 降至约 16.7 Hz。固定物理信道上的右酉测试通过；同一白化输入下总 MSE、误差谱、高斯互信息和发射协方差不变，有限 QPSK SER 可以改善或恶化。[传统基线](b_baselines.md) · [数学与经典解](b_math.md) |
| C · 发射独立收益 | 65 个候选中有 46 个通过资源校准与独立复验。T0–T8、R0–R5、三种 SNR 及两种 CSI 共 180 个主单元、720 个配对读数。一般化发射族的 18 个保护链路交叉验证通过，直接传播、单位脉冲和独立显式乘积的最大差为 \(9.16\times10^{-16}\)，报告分别保留 \(G\)、\(HG\)、\(AHG\) 与接收后分解。逐状态发射收益未在原生长时延的独立复验达到门槛。[协议](cd_search.md) · [原始扫描](../../results/ntn_v2/c-scan.json) · [三路交叉验证](../../results/ntn_v2/c-integration.json) |
| D · E4 数值参照 | 小网格生成 864 个分别以 MSE、条件 SER 为目标的独立参照，均通过经验资源复验。两个目标各有 oracle 与 observed 分支。非固定的 816 个问题均耗尽初步迭代预算。CH6 加预算后有 9/32 个配对问题改善设计目标；仍以 best-found feasible 报告。[参照与初值/轨迹](../../results/ntn_v2/d-e4.json) · [压缩轨迹](../../results/ntn_v2/d-e4-traces.jsonl.gz) · [预算核查](followups.md) |
| 反馈与老化对照 | 600 km、50° 仰角的串行调度含约 5.34 ms 导频到载荷间隔。旧导频估计共同用于两端时，CH5/6 选窗方案平均 SER 约为 96.88%/81.99%，同一迟到载荷的完整 CSI 参照为 1.90%/11.07%。短相干时间与反馈等待在该调度下主导误差。模型未引入更近的接收刷新或跟踪。[模型和预算](aging.md) · [36 个原始对照](../../results/ntn_v2/aging.json) |

## 收益归因和边界

C 初扫在 CH6、10 dB、导频观测条件下，固定 CP 从 R0 换到 R5 的平均 SER 改善为 **6.90 个百分点**，这是接收能力收益。同场景 T6 的逐状态收益只在完整 CSI 的初扫露出两个信号。原尺寸独立复验中，R4/R5 的逐状态相对统计固定收益为 0.201/0.209 个百分点，两个配对区间下限都是零；扩展网格分别为 0.137/0.065 个百分点。两种网格的导频观测与完整 CSI 分支均未越过预登记的 0.2 个百分点区间下限。部分发射候选相对 CP 有固定波形收益；合成 CH7 的重复单位是固定信道下的新 QPSK 和噪声样本，这类读数不提供新信道分布泛化证据。主扫描各单元区间用于筛选，未按所有单元作多重假设确认。[独立复验](followups.md)

D 在已定义的小网格数值参数化上运行。T2/T3 为块间共享相位，T4/T5 使用两层既定 Givens 耦合，T7 固定一对 CP 样点与载波列，T8 覆盖整个复样点矩阵的坐标。发射域横跨结构化、非酉、子空间可变和一般矩阵；每个约束内的数值解仍受初值与方向预算影响。SER 设计目标对有限设计 QPSK 词条件化并积分高斯噪声，评分使用独立词与时域噪声。所有实际可观测设计仍依赖导频 LS 和已知首径时间、名义频移；鲁棒接收使用局部误差模型，部署还涉及估计与跟踪、频谱模板、可靠反馈和流水线时序。本轮范围覆盖已收到的 A–D2，未重新做低维字典或神经网络确认验收。

## 复现命令

进入 WSL 项目根，按双环境文档准备固定版本后运行。34 项单测和 18 个广义链路交叉验证已通过。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pixi install --locked
pixi run --locked ntn-v2-tests
pixi run --locked ntn-v2-channels
pixi run --locked ntn-v2-math
pixi run --locked ntn-v2-baselines
pixi run --locked ntn-v2-search
pixi run --locked ntn-v2-integration
pixi run --locked ntn-v2-e4
pixi run --locked ntn-v2-aging
pixi run --locked ntn-v2-search --config configs/ntn_v2/c-repeat-small.json --output results/ntn_v2/c-repeat-small.json
pixi run --locked ntn-v2-search --config configs/ntn_v2/c-repeat-wide.json --output results/ntn_v2/c-repeat-wide.json
pixi run --locked ntn-v2-e4 --config configs/ntn_v2/d-stronger.json --output results/ntn_v2/d-stronger.json --trace results/ntn_v2/d-stronger-traces.jsonl.gz
```
