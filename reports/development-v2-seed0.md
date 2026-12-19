# seed0 v2 完整开发矩阵运行记录

日期：2026-11-18。状态：开发运行完成，**尚待 Tester 独立复算**；不是正式冻结或最终测试结果，不推断迁移。

## 方法与运行

先执行 `.\.venv\Scripts\python.exe scripts/run_development_v2.py --help` 核对参数，再以默认正常配置执行只读 preflight，退出码均为 0。十个配置全部可行；估计 50 blocks、690 fits、3100 scores、110400 更新步和 960 次额外选列梯度。preflight 排除 1422 测试行、保留 2466 非测试行，报告测试预测 0。

执行前校验 preflight 中全部 13 项输入和代码哈希与已核验 smoke 的对应值一致；运行后再次检查均未变。完整路径与 SHA-256 保存在运行目录 `command.json` 和 `preflight.json`；例如 runner `6f7cdc2bd5e2453b8b178d50fdafbc06934d40d9a9b1975543d4e8d21b99fa78`、实现 `1a17eb7f8ebacd89eaaff3710327a41d7365ba66fc0a69bc37b5eb7c2d392e30`、配置 `1a6c19b08878bd617224e209bd677d5be08d0d00d297d5fe7ad1173d06a09179`。

运行目录：`artifacts/development_v2/seed0-20261118-full-8dbd26111b8640c99d3cf75c9f218b46/`，事先确认不存在。实际命令：

```powershell
.\.venv\Scripts\python.exe scripts/run_development_v2.py --config configs/development_v2.json --execute-development --output artifacts/development_v2/seed0-20261118-full-8dbd26111b8640c99d3cf75c9f218b46
```

同步 `subprocess.run` 设置 `timeout=900` 秒，未后台运行、未重试。退出码 0，进程墙钟 109.0 秒；runner 主循环 104.7553 秒。原 stdout、stderr 与命令信息保存在运行目录。完成标记 `complete=true`、scope `development_only_not_frozen`、CPU 4 threads；记录 690 fits、3100 scores、test_predictions=0。

执行前可用空间 28,973,871,104 bytes，超过 1 GiB 且有余量。工程 smoke 的保守估算约 0.70 GiB，现有 runner 没有产物大小硬限制；本次同步执行**没有实时大小监控**，1 GiB 不是运行时硬限制。完成后立即核查（含命令和日志）实际 86,682,325 bytes，低于 1 GiB；未扩大预算。

## 开发选择

每个方法 q1 有 20 项选择（4 环境×5 draw），q2 有 30 项（6 环境对×5 draw）。下表收益是相对各自 M0 的 dev 类别×环境宏平均增益，BreakRate 为初始正确变错误的比例；平均值含 M0 回退，以百分点表示，并非独立样本或迁移效果。

| 方法 | q | 修复选择 | M0 回退 | 平均 dev 收益（百分点） | 平均 BreakRate（百分点） | 整数破坏分布 |
|---|---:|---:|---:|---:|---:|---|
| concept_dense_bias_pooled | 1 | 8 | 12 | 0.4262 | 0.1786 | 0/168 ×14；1/168 ×6 |
| concept_dense_bias_pooled | 2 | 10 | 20 | 0.3558 | 0.1587 | 0/168 ×22；1/168 ×8 |
| concept_dense_fixed_bias_pooled | 1 | 8 | 12 | 0.4305 | 0.1488 | 0/168 ×15；1/168 ×5 |
| concept_dense_fixed_bias_pooled | 2 | 11 | 19 | 0.3166 | 0.1587 | 0/168 ×22；1/168 ×8 |
| concept_sparse_pooled | 1 | 9 | 11 | 0.2019 | 0.2083 | 0/168 ×13；1/168 ×7 |
| concept_sparse_pooled | 2 | 7 | 23 | 0.3010 | 0.0595 | 0/168 ×27；1/168 ×3 |
| concept_sparse_consistent | 1 | 9 | 11 | 0.2019 | 0.2083 | 0/168 ×13；1/168 ×7 |
| concept_sparse_consistent | 2 | 10 | 20 | 0.2412 | 0.1587 | 0/168 ×22；1/168 ×8 |
| visual_dense_bias_pooled | 1 | 14 | 6 | 1.2349 | 0.1840 | 0/163 ×14；1/163 ×6 |
| visual_dense_bias_pooled | 2 | 21 | 9 | 1.1578 | 0.3067 | 0/163 ×15；1/163 ×15 |

M0 的收益和破坏为零。上述是 runner 保存选择对应指标的描述，不是独立重算或统计推断；详细记录见 `selections.json` 与 `candidates.jsonl`。

## 只读产物核查与限制

- 3100 条唯一候选指标、3100 个候选 NPZ、250 项选择；逐个检查候选数值数组均有限，logits 形状均为 2466×2。
- 850 个 alpha=0 候选的 logits 与相应初始头逐元素相等，缩放 weight/bias Delta 均精确为零；初始数值数组有限。
- `initial.npz` 的 split 仅含 train、feedback_pool、reference、dev，共 2466 行；完成标记报告测试预测 0。未读取或评分最终测试预测。
- 此处未独立重算所有指标及选择；请 Tester 基于保留的原始产物独立复算。原始初始头 seed/训练缓存 provenance 仍有 smoke 报告所述缺口，当前一致性不能补证来源。
- 无正式测试、多 seed、统计或冻结结论；不依据本结果修改参数或扩展网格。
