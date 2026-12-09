# NTN V4 第二阶段证据补充

按 claim_index.json 查看窗映射、发射子空间和资源连续性结论。每条结论连接到逐种子整数计数、可取的 NPZ 文件和独立复核。单帧筛选的原始方案与资源修复各自保留，并在同一物理种子上成对链接。修复的结果属于查看队列后的同信道探索，将由后续未见原生信道验证其普适性。

解包后运行：

~~~sh
OPENBLAS_NUM_THREADS=1 python -I evidence_supplement_replay.py
~~~

运行依赖 Python 3.12、NumPy 和 SciPy。可重算通信链、分层 bootstrap、主要结构反事实和同一批资源验证词下的连续帧检测。原 V3 补齐包和 V4 检查点包可以分别重放。
