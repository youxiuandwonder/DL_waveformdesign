# NTN V4 结论、数值和复现

打开 claim_index.json 查看每条结论对应的实验、逐种子整数计数、原始矩阵、匹配组及独立校验。各层的矩阵覆盖范围载明在索引中。V3 历史证据另见 evidence_v3 补充包。

解包后运行 OPENBLAS_NUM_THREADS=1 python -I evidence_replay.py。独立程序只使用 NumPy、SciPy 和标准库，逐例校验通信链、SHA-256、所声明的配对不变量及附有整数计数的原始病例。完整格点结果含不同 SNR 之间共享的物理种子，应以物理轨迹为单位计算不确定性。Native AFDM 和 OTFS 的接收坐标可随波形改变，接收分析矩阵无需逐元素相同。
