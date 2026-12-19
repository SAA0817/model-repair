# 何时能把分类器修复迁移到其他环境？

这是 Junqi Mao 的 NYU Honors Machine Learning 项目。本轮最终实验使用本地 CPU 与已缓存的 CLIP 特征完成。本目录保留实验记录、程序、逐图分数和正式报告。[仓库首页](../README.md) · [复现与数据说明](../docs/reproduction.md) · [额外敏感性分析](../docs/sensitivity.md)

## 先读结论

1. 在保持四个错误的反馈预算不变、将反馈从一个环境扩展到两个环境后，按梯度选列的稀疏修复在 bed 上提高 0.219 个百分点，在 car 上下降 0.133 个百分点。两环境等权平均变化为 **+0.043 个百分点**，97.5% 配对图像区间为 [−0.141, +0.255]。六种配对中 bed 五正一平，car 五负一平（各对共用部分样本，彼此相关）。
2. 双环境中，梯度选列相对三条随机选列策略的平均差为 **−0.047 个百分点**，97.5% 区间为 [−0.247, +0.134]，随机策略的非目标破坏率更高。两项主要区间均跨零，尚未观察到稳定的平均优势。
3. 与稀疏平均损失相比，优化最差环境的损失变化使平均迁移增益从 +0.018 升至 +0.045 个百分点，非目标破坏率从 0.078% 降至 0.063%（描述性比较）。每个种子的 30 组双环境反馈中，平均损失稀疏策略有 23 组保留原模型，3 组改善，4 组退步。
4. 这一轮 11,400 次拟合在本地 CPU 上耗时约 26.7 分钟，测试前冻结 557 个文件。一次性锁定评估后，独立核查脚本复核了 32,000 条分组计数及 20,000 个重抽样估计。

## 本地文件

| 内容 | 位置 |
|---|---|
| 推荐提交的英文报告 | [PDF](output/pdf/Junqi_Mao_Model_Repair_Final.pdf) |
| 可编辑稿 | [Word](output/docx/Junqi_Mao_Model_Repair_Final.docx) |
| 排版源稿与引用 | [Markdown](paper/report.md) · [九篇文献](paper/references.json) |
| 实验设计和两项主要比较 | [拟合前记录](PLAN.md) · [描述性补充](DIAGNOSTICS.md) |
| 最终测试前的校验 | [候选复算](evidence/verified.json) · [冻结清单](evidence/freeze.json) |
| 最终测试记录 | [开始标记](evidence/test_open.json) · [评分完成](evidence/test_done.json) · [复核结果](evidence/audit_test.json) |
| 主要结果 | [两个配对比较](results/primary.csv) · [分种子](results/primary_by_seed.csv) · [分环境对](results/primary_by_pair.csv) |
| 方法与损害 | [方法表](results/methods.csv) · [初始模型](results/baseline.csv) · [逐组整数计数](results/raw_counts.csv) |
| 补充诊断 | [各种变化来源](diagnostics/descriptive.csv) · [按抽样编号分解](diagnostics/draw_sensitivity.csv) · [编辑后正负变化](diagnostics/edits.csv) |
| 开发记录 | [开发集入选结果](evidence/dev.csv) · [反馈图像](evidence/feedback.csv) · [训练图像的标签检验](evidence/training_tag_check.csv) |

## 实验口径

- **P1，多次初始化。** 两个分类头各从 0 到 9 训练十次，保持训练集、全批次顺序和超参数不变，仅改变随机初始化。10 次全部支持四种单环境和六种双环境配置；每个配置抽五次，每次四个错误，同一反馈组合的所有方法共用图像（200 个位置涉及 42 张不同图片）。两类初始模型在 2,466 张非测试图片上各自只产生一组预测。
- **P2，随机特征对照。** 稀疏策略每次新增一列，共选四列；随机选择沿用相同优化顺序、固定偏置与开发集门槛。三个随机序列分别选模型后等权平均，所有方法均保留未修复选项，用于对照选列策略本身的作用。
- **P0，锁定后的单次测试。** 对 197 张同环境新图、183 张 bed、176 张 car 和 866 张其他图片评分。在非测试数据中，bed 与 car 仅出现在初始训练集（共 237 张），在修复反馈、参考集和开发集中完全排除。开发门槛要求八个环境与类别组合等权的准确率增益为正，且原本正确的图里被改错的比例不超过 1%。
- **比较 A。** 在按梯度选列的稀疏模型上，每个双环境修复的迁移增益减去两个对应单环境修复增益的平均，各环境对等权。**比较 B。** 在相同双环境反馈上，按梯度选列的迁移增益减去三次随机选列策略的均值。迁移增益在 bed 和 car 各自计算相对原模型的准确率变化，再等权平均。
- 两项比较共享 10,000 次按环境分层、按图像配对的重抽样，每项给出 97.5% 百分位区间（固定已训练模型、反馈抽样及环境）。结果表中 `pp` 表示百分点，`pct` 表示百分比。

## 离线复算

从仓库根目录运行以下三条命令。使用 Python 3.10 或更新版本及 NumPy。原始环境为 Python 3.10.10 和 NumPy 1.24.2。

```powershell
python -B scripts/check_choices.py
python -B Repair-Final/replay.py
python -B scripts/sensitivity.py
```

程序直接读取已存的逐图分数，核对 32,000 条分组计数和两万次区间统计量，并在临时目录复现全部表格与原表逐项对照。仓库包含缓存特征、小型线性分类头和复核分数；历史开发集图的汇总数据见 [summary.csv](../Model-Repair-Review/analysis/summary.csv)。

## 如何追踪执行顺序

1. 先读 [PLAN.md](PLAN.md)。`src/heads.py` 锁定原始输入、训练分类头并检查每个反馈单元。`src/fit.py` 生成候选和保存逐项开发分数。两步都只对非测试集做推断。
2. `src/synthetic.py` 用已知结果的模拟分数核对主分析和第二套核算代码。`src/diagnose.py`、`src/sealaux.py` 分别核对训练标签和额外的描述性统计。`src/verify.py` 独立复算已保存的权重更新、开发集指标、反馈配对和入选模型。
3. `src/score.py freeze` 写入冻结记录。`src/score.py evaluate` 为一次性执行，已有开始标记时拒绝重新运行。仓库保留了开发集选择复算所需的 `run/choices.npz`，测试分数是 `run/heldout.npz`。日常复核使用上面的 replay.py。
4. `src/analysis.py` 生成主分析，`src/audit_test.py` 以另一种算法独立复算，`src/secondary.py` 生成描述性表格。项目框架、核心研究问题与最终科学判断均由作者本人主导，AI 工具在迭代循环中辅助方案起草、代码执行、结果分析、制图与文本润色（详见英文报告第 8 页 9.3 节）。

本轮实验聚焦 MetaShift 猫狗子集与固定 CLIP ViT-B/32 特征，在相同 CPU 后端下完成复算验证；研究范围与后续拓展方向详见英文报告第 8 页。
