# 恢复与验证 NTN V4

项目工作树位于 WSL 的 `/home/alan/waveform-ml`，发布分支为 `research/ntn-v4`。实验前预测冻结于 `995be76`，归档实验代码和最终审计对应 `47481bd`。

`EXECUTION_STATE.json` 保存实际执行状态和产物 SHA-256。`TASK_QUEUE.json` 保存任务定义和同步后的状态。`EXPERIMENT_LEDGER.jsonl` 保留各次验证、状态变更及输入签名迁移记录。`DECISION_LOG.md` 记录研究边界和执行决策。

## 已完成的 V4

在仓库根目录使用锁定的 Python 环境核对现有产物：

```bash
pixi run --locked python -m research.run_v4 --verify-only
pixi run --locked python -m research.run_v4 --verify-only --task oracle_compact_comparison
```

`--verify-only` 为只读操作，逐项校验已完成任务的输入和输出。对当前已完成的 V4，`--resume` 也只执行同样的校验。缺失产物或校验失败时命令返回非零并指出问题，不会重跑已完成的任务，也不会改写完成记录。

完整校验需要原工作树的 `results/ntn_v4/`。全新克隆只含源码和状态记录。公开版本的证据及独立重放入口见 [V4 Release](https://github.com/youxiuandwonder/DL_waveformdesign/releases/tag/ntn-v4) 和 [V4 完成报告](completion.md)。Release 包覆盖报告指定的结论；全量本地检查所需的文件和哈希以 `EXECUTION_STATE.json` 为准。

## 尚未完成的检查点

对于包含未完成任务的状态，使用 `pixi run --locked python -m research.run_v4 --resume`。可用 `--task` 指定任务。已完成项先校验原产物；未完成项在前置条件满足后执行。额度检查发现 5 小时剩余额度低于 5% 时保存检查点并暂停。
