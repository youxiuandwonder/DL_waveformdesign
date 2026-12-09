# V4 新原生信道注册确认的配对证据

本包涵盖全部 24 个新 CH6 物理种子上的 CP、冻结最强固定波形与相邻帧资源约束方案。每组共用信道、观察、测试词及原始噪声。冻结协议、独立资源审计、整数计数和原始数组通过 claim_index.json 连到同一结论。独立重放使用 Python 3.12、NumPy 和 SciPy。

~~~sh
OPENBLAS_NUM_THREADS=1 python -I evidence_replay.py
~~~

主指标的符号为固定方案 SER 减去连续资源方案 SER，正数对应后者改善。预注册比较使用当前完整发射与接收 CSI。实时估计性能和不同波形切换的边界另需实验。
