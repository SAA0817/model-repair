"""Build a factual report from saved pilot outputs; never score final test data."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN_OUT = (ROOT / 'reports').resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        type=Path,
        help='Directory to write generated report, CSV, provenance, and figures.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate pilot assertions and render the Markdown report in memory without writing files.',
    )
    parser.add_argument(
        '--allow-overwrite-frozen',
        action='store_true',
        help='Explicitly permit writing into reports/, which contains hash-locked 2026-11-17-full-experimental-report.md.',
    )
    args = parser.parse_args()
    if not args.dry_run and args.output is None:
        sys.exit(
            'Refusing to overwrite hash-locked reports/2026-11-17-full-experimental-report.md '
            '(locked in Repair-Final/evidence/supplement.json). Pass --dry-run or --output <dir>.'
        )
    out = FROZEN_OUT if args.output is None else args.output.resolve()
    if not args.dry_run and out == FROZEN_OUT and not args.allow_overwrite_frozen:
        sys.exit(
            'Refusing to overwrite hash-locked reports/2026-11-17-full-experimental-report.md. '
            'Use a separate --output directory or pass --allow-overwrite-frozen.'
        )
    return args, out


ARGS, OUT = parse_args()
FIG = OUT / 'figures'
if not ARGS.dry_run:
    FIG.mkdir(parents=True, exist_ok=True)


def load(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v).replace('|', '/') for v in row)+' |' for row in rows])


def link(label, path):
    rel = os.path.relpath(ROOT / path, OUT).replace('\\', '/')
    return f'[{label}]({rel})'


records = load('artifacts/pilot/development_results.json')
selected = load('artifacts/pilot/selected_configs.json')
audit = pd.read_csv(ROOT/'artifacts/initial/development_audit.csv')
splits = pd.read_csv(ROOT/'data/processed/metashift/split_counts.csv')
provenance = load('artifacts/features/provenance.json')
concepts = load('configs/concepts.json')['concepts']
assert len(records) == 54 and len(selected) == 18
assert all(r['evaluation_scope'] == 'development_only_not_transfer_evidence' for r in records)
assert all(r['budget'] == 16 and r['coverage'] == 4 and r['model_seed'] == 0 for r in records)
assert all(r['selection'] == 'no_repair' for r in selected)
rows = []
for r in records:
    rows.append({'method': r['method'][:2], 'lambda': r['preservation'], 'draw': r['draw'],
                 'gain': r['development']['macro_gain_pp'],
                 'break': 100*r['development']['break_rate'],
                 'feedback_gain': r['feedback']['gain_pp'],
                 'worst': 100*r['development']['worst_group_accuracy'],
                 'accuracy': 100*r['development']['accuracy']})
df = pd.DataFrame(rows)
assert (df.gain > 0).sum() == 15 and (df['break'] <= 1).sum() == 2
assert not ((df.gain > 0) & (df['break'] <= 1)).any()
labels = {'M1':'视觉权重头 / pooled', 'M2':'概念权重头 / pooled',
          'M3':'稀疏概念 / pooled', 'M4':'稀疏概念 / 环境一致性',
          'M5':'概念权重头 / 环境一致性', 'M6':'视觉权重头 / 环境一致性'}
colors = dict(zip(labels, plt.get_cmap('tab10').colors[:6]))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.grid': True, 'grid.alpha': .15})

# Figure 1: actual feedback availability, not model performance on test data.
errors = audit.query("representation == 'concepts' and split == 'feedback_pool'").pivot(
    index='environment', columns='label', values='errors').reindex(['wall','window','ground','table'])
fig, ax = plt.subplots(figsize=(8,4.6), constrained_layout=True)
x = np.arange(4)
for j, label in enumerate(['cat','dog']):
    bars = ax.bar(x+(j-.5)*.34, errors[label], width=.34, label=label, color=['#2563eb','#e87824'][j])
    ax.bar_label(bars, padding=3)
ax.axhline(8, color='#b91c1c', linestyle='--', label='B=16, q=1: need 8 per class')
ax.set(xticks=x, xticklabels=errors.index, ylabel='Initial-model errors in feedback pool',
       ylim=(0,15), title='Feedback availability limits the coverage experiment')
ax.legend(fontsize=9)
if not ARGS.dry_run:
    fig.savefig(FIG/'feedback_availability.png', dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(13,5.2),constrained_layout=True)
for method, data in df.groupby('method'):
    axes[0].scatter(data['break'],data.gain,c=[colors[method]],label=method,s=43,alpha=.8)
    axes[1].scatter(data.feedback_gain,data.gain,c=[colors[method]],label=method,s=43,alpha=.8)
axes[0].axvline(1,color='#b91c1c',linestyle='--',linewidth=1.3,label='1% damage budget')
axes[0].axhline(0,color='gray',linewidth=1)
axes[1].axhline(0,color='gray',linewidth=1)
axes[0].set(xlabel='Development BreakRate (%)',ylabel='Development macro-group gain (pp)',
            title='No candidate has positive gain within 1% damage')
axes[1].set(xlabel='Feedback accuracy gain (pp)',ylabel='Development macro-group gain (pp)',
            title='Fitting feedback does not ensure fresh-sample improvement')
axes[0].legend(fontsize=8,loc='lower left',ncol=2)
axes[1].legend(fontsize=8,ncol=3,loc='lower left')
fig.suptitle('All 54 development-only candidates; overlapping points are possible',fontsize=12)
if not ARGS.dry_run:
    fig.savefig(FIG/'development_tradeoffs.png',dpi=180)
plt.close(fig)

initial_rows = []
for split in ['train','feedback_pool','reference','dev']:
    entries = []
    for rep in ['concepts','visual']:
        a = audit.query('representation == @rep and split == @split')
        n, e = int(a.n.sum()), int(a.errors.sum())
        entries.append(f'{n-e}/{n}（{100*(1-e/n):.2f}%）')
    initial_rows.append([split,*entries])
initial_table = table(['分区','概念头正确数 / 总数（准确率）','视觉头正确数 / 总数（准确率）'],initial_rows)

mean_rows = []
for (method, lam), values in df.groupby(['method','lambda'],sort=True):
    mean_rows.append([method, f'{lam:g}',f'{values.gain.mean():+.2f} ± {values.gain.std(ddof=1):.2f}',
                      f'{values["break"].mean():.2f}', f'{values.feedback_gain.mean():+.2f}',f'{values.worst.mean():.2f}'])
mean_table = table(['方法','λ','开发宏平均组增益（pp，均值 ± SD）','开发 BreakRate（%）',
                    '反馈准确率增益（pp）','开发最差组准确率（%）'],mean_rows)

all_table = table(['方法','λ','抽样','开发组增益（pp）','BreakRate（%）','反馈增益（pp）','开发最差组（%）'],
                  [[r.method,f'{getattr(r,"_1"):g}',r.draw,f'{r.gain:+.3f}',f'{getattr(r,"_4"):.3f}',
                    f'{r.feedback_gain:+.3f}',f'{r.worst:.3f}']
                   for r in df.sort_values(['method','lambda','draw']).itertuples(index=False)])
split_cols = ['environment','label','train','feedback_pool','reference','dev','test_seen','test_unseen','test_non_target']
split_table = table(['环境','类别','训练','反馈池','参考','开发','Seen 测试','Unseen 测试','非目标测试'],
                    splits[split_cols].values.tolist())
edit_rows = []
for r in sorted(records,key=lambda r:(r['method'],r['draw'])):
    if r['method'].startswith(('M3','M4')) and r['preservation'] == 10:
        edit_rows.append([r['method'][:2],r['draw'],'；'.join(concepts[j] for j in r['edit']['columns'])])
edit_table = table(['方法','抽样','选中概念（λ=10）'], edit_rows)

feedback_sets = {r['draw']: set(r['feedback_ids']) for r in records}
overlap_table = table(['抽样对','共享图像数','单个反馈集被共享的比例'],
                      [[f'{i} / {j}',len(feedback_sets[i]&feedback_sets[j]),
                        f'{100*len(feedback_sets[i]&feedback_sets[j])/16:.2f}%']
                       for i,j in itertools.combinations(sorted(feedback_sets),2)])

feasibility = load('artifacts/initial/feedback_feasibility.json')
feas_rows=[]
for b in [16,32,64]:
    feas_rows.append([b,*[f"{sum(r['feasible'] for r in feasibility if r['budget']==b and r['coverage']==q)}/{sum(1 for r in feasibility if r['budget']==b and r['coverage']==q)}" for q in [1,2,4]]])
feas_table = table(['反馈总量 B','q=1，可行 / 组合数','q=2，可行 / 组合数','q=4，可行 / 组合数'],feas_rows)

text = r'''# 解释引导的模型修复何时能够跨环境泛化？
# 数据准备、实验实现与首轮 Pilot 完整报告

**报告日期：2026 年 11 月 17 日**  
**研究依据：Junqi Mao 的项目 proposal《When Does Explanation-Guided Model Repair Generalize Across Environments?》**  
**报告范围：截至本次整理时已保存的数据审计、初始模型与首轮开发集 pilot。**

> 本文是当前已完成工作的完整阶段报告，不是研究问题已经全部回答的期末论文。没有新增训练、修改原有结果或计算最终测试成绩。所有数值来自项目现存输出；后续方案明确标为待执行。

## 摘要

本项目研究：在反馈数量固定时，反馈的环境覆盖是否影响模型修复迁移，以及稀疏概念编辑和环境一致性目标能否带来超越分类头重训练的收益。当前实现冻结 OpenAI CLIP ViT-B/32，以 64 个任务知识概念的图文相似度构造概念分类头，并以 512 维视觉特征分类头作对照。

已下载并校验 MetaShift 猫狗子集的 3,895 张图像，经过 7 对近重复图像合并后保留 3,888 张；Waterbirds 的 11,788 张图像也已就绪。主实验第一版使用 wall、window、ground、table 作为允许修复的环境，bed、car 作为修复时未见环境。初始训练、反馈候选、参考、开发及三类最终测试样本互不重叠。

可行性审计发现，初始概念模型在 551 张反馈候选中只有 47 个错误，且类别与环境分布不均。原定 B∈{16,32,64}、覆盖 q∈{1,2,4} 的 33 个具体环境配置，仅 B=16、q=4 可执行。因此，目前尚未完成固定预算下的单环境与多环境对照。

在唯一可行条件下，六种方法、三次反馈抽样和三个保持系数组成 54 个修复候选。其中 15 个具有正的开发集宏平均组准确率增益，2 个满足 BreakRate≤1%，但没有候选同时满足这两个条件；18 个“方法 × 抽样”的模型选择均保留初始模型。结果表明当前配置存在明显的反馈拟合与新样本保持之间的冲突，但**不能据此判断跨环境迁移成功或失败，也不能宣称某方法总体优越**。

## 1. 研究问题与当前证据边界

| 问题 | 预定检验 | 当前状态 |
|---|---|---|
| RQ1：增加反馈环境覆盖是否改善迁移？ | 固定 B，比较 q=1/2/4 | 原预算下无法构造覆盖对照，未检验 |
| RQ2：概念引导编辑是否优于普通重训练？ | 相同反馈、参考、调参预算，比较概念与视觉方法 | 已有开发集候选比较；缺少最终测试与强基线调优，未得结论 |
| RQ3：环境一致性目标能否改善迁移并限制损害？ | 同一初始概念头下 M3 vs. M4 | 开发集上出现不同权衡；迁移尚未检验 |
| 概念坐标是否具有独立价值？ | 原坐标 vs. 保持初始输出的正交旋转 | 仅完成等价性单元检查，实际消融未运行 |

“未见环境”严格指**未出现在修复反馈、参考数据和修复超参数开发数据中**，不意味着从未出现在初始训练或 CLIP 预训练中。不能把本实验描述成完全未见领域上的零样本泛化。

## 2. 数据来源、下载与质量控制

### 2.1 MetaShift

元数据取自作者仓库的 `full-candidate-subsets.pkl`。图像先根据 GQA 官方 ZIP 索引定位；为避免下载整个约 21.8 GB 的图像包，优先从 Stanford Visual Genome 官方单图地址获取，必要时以 HTTP Range 读取 GQA。每张文件必须匹配 GQA 索引中的字节长度和 CRC，并完成图像解码；另记录文件与解码像素的 SHA-256。

下载前排除 65 个同时属于猫和狗上下文子集的 ID，得到 3,895 张图像，总计 524,754,446 字节。相同 ID 不重复保留，解码像素相同的图像按组处理。进一步使用 pHash 距离≤4 筛查，找到 7 对候选，已逐对视觉复核；它们是同图或几乎相同画面，因此保守地合并为同组，得到 3,888 张代表图像。

合并时取全部成员上下文标签的并集，随后才划分环境。这可避免同一场景以不同压缩或裁剪版本进入反馈和测试。pHash 阈值筛查不能保证发现所有近重复，标签清理也不能保证原始标注绝无噪声。

### 2.2 Waterbirds

已从原作者 pangwei 的 WILDS 镜像下载固定 revision 的压缩包，校验 SHA-256 后解压。元数据包含 11,788 张图像，路径核对缺失数为 0。保留官方划分：训练 4,795，验证 1,199，测试 5,794。

| 官方分区 | 类别 y=0 / 背景 place=0 | y=0 / place=1 | y=1 / place=0 | y=1 / place=1 |
|---|---:|---:|---:|---:|
| Train | 3,498 | 184 | 56 | 1,057 |
| Validation | 467 | 466 | 133 | 133 |
| Test | 2,255 | 2,255 | 642 | 642 |

**Waterbirds 尚未提取特征、训练或修复**，上述数字仅为数据准备结果。两种背景不能支持“两个背景都用于反馈后，再测试第三个未见背景”的设计；后续必须区分跨背景迁移实验和双背景组鲁棒性实验。

## 3. 环境定义与分区协议

允许修复环境为 wall、window、ground、table；held-out 环境为 bed、car。图像可能具有多个上下文标签，因此代码先优先分配 held-out 环境，再按上下文的总体频数从少到多分配允许环境，形成互斥的主环境。全部原始标签仍保留，隔离检查针对所有标签，而非仅主环境。

去重后按“主环境 × 类别”分层，分区随机种子为 20261115。允许环境按 40%/30%/10%/10%/10% 分配训练、反馈池、参考、开发和 seen 测试，整数取整后的剩余样本进入最后一项。held-out 与其他环境按 40%/60% 分配训练和各自测试。

| 分区 | 数量 | 用途 |
|---|---:|---|
| 初始训练 | 1,551 | 估计标准化参数并训练分类头 |
| 反馈候选池 | 551 | 找出初始概念头错误并抽取 F |
| 参考集 R | 182 | KL 预测保持约束 |
| 开发集 | 182 | 修复候选选择 |
| Seen 最终测试 | 197 | 反馈环境内的新样本表现，尚未评估 |
| Unseen 最终测试 | 359 | bed/car 迁移，尚未评估 |
| 非目标最终测试 | 866 | 未带六个选定标签的 other 样本，尚未评估 |

参考集实际为 182 张，而不是最初建议的 256 张；所有方法使用同一集合。“单环境反馈”原本只限制错误反馈 F 的覆盖，固定参考集和开发集仍可覆盖多个允许环境，必须据此解释覆盖实验。

最终测试图像已经参与去重审计和冻结编码器特征缓存，但未用于查询模型准确率、选择修复或超参数。**“保留最终测试”不等于从未访问其图像字节。** 完整分层数量列于附录 A。

## 4. 特征、概念表示与初始模型

### 4.1 表示

固定编码器为 OpenAI CLIP ViT-B/32，图像特征和文本特征作单位范数归一化。原始概念分数为图像与概念文本的余弦相似度；64 个概念在提取和修复前固定，文本模板为 `a photo of {concept}.`，涵盖类别、外观、姿态和场景上下文。概念分数**不是经过校准的概念存在概率**。

概念库含 `a cat`、`a dog` 等类别名称，也包含 `a bed`、`a car` 等上下文名称；它属于任务知识输入，不能宣称实验对 held-out 环境语义完全无先验知识。当前是 CLIP 文本相似度线性概念模型，不应不加限定地称为完整复现某篇 PCBM 论文的训练流程。

两种输入分别为 64 维概念分数和 512 维视觉特征。每个维度的均值和标准差仅由训练集估计，标准差下限为 10^-6。全部特征均为有限数；特征提取使用 GPU/fp16，分类头优化在 CPU 上以 float32 进行。

### 4.2 初始训练

令标准化表示为 z(x)，初始模型为：

$$f_0(x)=\operatorname{softmax}(Wz(x)+b).$$

两个分类头分别随机初始化，model seed=0，使用全批次 Adam，学习率 0.02，weight_decay=0.01，训练 500 步。初始训练同时更新权重和偏置，没有执行分类头正则化搜索或开发集早停。因此二者是已实现的基础基线，尚不能视为充分调优的强基线。

@@INITIAL@@

视觉头训练准确率明显高于开发准确率，提示需要检查有限数据下的拟合与正则化；这不是已经识别出的因果解释。两种表示的初始准确率不同，因此修复收益的跨表示比较不能单独归因于“解释”的作用。

## 5. 反馈可行性审计

反馈由初始概念头的错误构成。每个被选环境包含相同数量的反馈，每个环境内 cat/dog 各半，不放回抽样。给定预算 B 和环境数 q，每个“环境 × 类别”单元格需要 B/(2q) 个错误。

| 环境 | Cat 错误 / 候选数 | Dog 错误 / 候选数 | 单环境平衡反馈最大 B |
|---|---:|---:|---:|
| wall | 7 / 87 | 4 / 57 | 8 |
| window | 3 / 55 | 9 / 57 | 6 |
| ground | 12 / 49 | 2 / 124 | 4 |
| table | 7 / 77 | 3 / 45 | 6 |

@@FEEDBACK_FIG@@

原矩阵的具体组合数为每个 B 下 C(4,1)+C(4,2)+C(4,4)=11，共 33 个：

@@FEAS@@

47 个总错误并不意味着能构造任意 32 个平衡反馈；限制来自最稀缺单元格。尤其 B=16、q=1 要求每类 8 个错误，没有环境满足；q=2 要求每类 4 个错误，仅 wall 达标，无法凑成环境对；q=4 每单元格需要 2 个，因而可行。

实际执行的每个反馈集共 16 张，每环境 4 张、每类 2 张。三次 draw 使用种子 20261115、20261116、20261117。抽样间的重叠为：

@@OVERLAP@@

ground/dog 恰好只有两个错误，因此每次都必须包含同样两张图像。抽样可以反映有限反馈选择的变化，不能作为独立数据集重复。所有方法收到相同图像，但这些图像未必都是初始视觉头错误。置信度匹配尚未完成。

## 6. 修复方法与优化实现

所有方法冻结编码器，修复时偏置也保持不变，只修改权重：

$$f_\Delta(x)=\operatorname{softmax}((W+\Delta)z(x)+b).$$

对于每个反馈环境 e，定义相对损失变化：

$$d_e(\Delta)=\widehat L_{F_e}(f_\Delta)-\widehat L_{F_e}(f_0).$$

Pooled 方法优化所有反馈样本的平均损失变化；环境一致性方法优化 max_e d_e(Δ)。因为当前每环境反馈数相同，pooled 也等价于环境平均。使用相对变化是为了衡量各环境相对自身起点的改善，并不保证任何环境都一定改善。

共同的保持与变化惩罚为：

$$\lambda\frac{1}{|R|}\sum_{x\in R}D_{KL}(f_0(x)\Vert f_\Delta(x))+\beta\|\Delta\|_F^2.$$

稀疏方法另要求非零概念列数不超过 k。六个候选方法如下：

| 编号 | 表示 | 权重更新范围 | 反馈目标 |
|---|---|---|---|
| M1 | 512 维视觉特征 | 全部权重 | Pooled |
| M2 | 64 维概念 | 全部权重 | Pooled |
| M3 | 64 维概念 | 最多 k=4 列 | Pooled |
| M4 | 64 维概念 | 最多 k=4 列 | 环境一致性 |
| M5 | 64 维概念 | 全部权重 | 环境一致性 |
| M6 | 512 维视觉特征 | 全部权重 | 环境一致性 |

M0 为不修复的初始模型，是所有增益的参照和开发选择的回退项。所谓“完整头重训练”在当前代码中实际是**完整权重矩阵更新、偏置冻结**；它并非完全无约束更新全部分类头参数。后续应统一名称，并检验允许偏置更新的强基线。

稀疏方法按当前目标梯度的列范数前向贪心选列，每加入一列，联合优化已选列。它是梯度贪心近似，不是遍历每个候选列并重拟合的精确贪心。每一轮重新创建 Adam 优化器，因此选列阶段之间优化器动量会重置。

本轮所有方法使用 Adam、学习率 0.02、共 160 次参数更新，β=0.01；稀疏方法四轮各 40 步，另有选列梯度开销。λ∈{0.1,1,10}。匹配更新步数不代表匹配实际耗时，也不代表每个方法都已收敛；本轮未保存可支持速度结论的计时结果。

## 7. 评价指标与开发选择

### 7.1 已计算指标

开发集按 8 个“类别 × 环境”组计算宏平均组增益：

$$G_{dev}=\frac{1}{8}\sum_g[\operatorname{Acc}_g(f_\Delta)-\operatorname{Acc}_g(f_0)].$$

报告以百分点 pp 表示，区别于相对百分比变化。开发 BreakRate 定义为：

$$\operatorname{BreakRate}_{dev}=\frac{\#\{x\in D_{dev}:f_0(x)=y, f_\Delta(x)\ne y\}}{\#\{x\in D_{dev}:f_0(x)=y\}}.$$

另外保存反馈准确率增益、开发总体准确率与开发最差组准确率。开发 BreakRate 只是允许环境新样本上的损害，**不是 proposal 中最终非目标测试集的 collateral damage 指标**。

### 7.2 选择规则

每个方法和 draw 的三个候选中，首先保留 BreakRate≤1% 的候选，再要求 G_dev>0，选择增益最大的候选；同分优先较小的权重变化范数。没有符合条件的候选时回退 M0。

概念头在开发集上初始正确 168 张，视觉头正确 163 张。1% 阈值对二者都只允许破坏 1 张图像：概念头 1/168≈0.595%，2/168≈1.190%；视觉头 1/163≈0.613%，2/163≈1.227%。这个离散分辨率会影响筛选，不能把 1% 阈值当作精确估计的连续风险预算。

### 7.3 尚未计算的正式指标

bed/car 上的环境宏平均迁移增益、other 非目标组准确率变化与 BreakRate、最终测试 worst-group accuracy 均尚未计算。开发组宏平均与未来的环境宏平均不是同一个统计量，报告不能混用。

## 8. 首轮结果

本轮共 6 方法 × 3 draw × 3 λ = 54 个候选。只有一个初始模型 seed、一个环境划分和一个可行覆盖条件。

| 开发筛选事件 | 候选数 |
|---|---:|
| G_dev>0 | 15 / 54 |
| BreakRate≤1% | 2 / 54 |
| 两者同时满足 | 0 / 54 |
| 最终选择修复的方法 × draw | 0 / 18 |

因此实际部署候选均为 M0。下面展示的是**筛选前的修复候选表现**，不能误读为最终选择后的成绩；回退 M0 的增益和损害按定义均为零。

### 8.1 全参数结果汇总

每行三个 draw。增益列报告均值±样本标准差（ddof=1），其余列为均值。SD 仅描述抽样间变化，**不是置信区间或显著性证据**；抽样共用初始模型、开发集和部分反馈。

@@MEANS@@

视觉方法的反馈增益相对其自身初始视觉头计算。由于反馈是概念头错误，视觉头初始可能已做对其中一些样本，因此视觉反馈增益不能直接解释为同一初始错误集合的修复比例。

### 8.2 收益与损害

@@TRADEOFF_FIG@@

左图包含全部候选。右图对比反馈准确率增益和开发宏平均组增益；两轴统计对象不同，仅用于显示二者可能脱节，不能当作同一指标的校准图。图中重叠点仍可能遮盖部分候选，完整数字见附录 B。

M2 在 λ=0.1/1 时可以把所有概念反馈错误修正，但开发宏平均组增益分别平均下降 16.27 和 6.85 个百分点。这直接说明**反馈拟合成功不足以证明对新样本有效**，但不是跨环境测试结果。

M4 在本轮较保守：三个 λ 下的平均开发损害都低于 M3，而平均组增益更接近零。然而接近零的变化可能部分反映较弱修复，不能仅凭低损害声称更有效。λ=10、draw=0 的 M4 在反馈和开发上均没有准确率变化；模型权重可能改变，不能据此认定模型完全未变。

视觉 pooled 方法在多个候选中出现正开发增益，但损害超过 1% 阈值。15 个正增益候选全部因损害限制被排除；另两个满足损害限制的候选分别为零增益或负增益。因此“不修复”由选择规则和当前候选空间共同决定，不代表所有潜在修复策略都不可能有效。

### 8.3 编辑概念的可检查性

以下完整列出 λ=10 下 M3/M4 三次 draw 的选列：

@@EDITS@@

多次选择了场景相关概念，但没有经过概念检测可靠性核验，也没有像素级或因果干预。因此只能说明编辑作用于哪些命名坐标，不能声称已经证明“模型依赖背景”或“已去除某种捷径”。M4 选中 bed 概念也不代表读取过 bed 测试成绩：概念名称来自预先固定的词表，其分数可在其他环境图像上取非零值。

## 9. 解释、局限与效度威胁

1. **覆盖对照缺失。** q=1/2 不可行，H1 没有被检验。不能用唯一 q=4 的结果支持多环境反馈更好。
2. **最终迁移未知。** 不曾计算 held-out 测试模型成绩，不能对标题中的核心问题作肯定或否定回答。
3. **开发选择偏差。** 本文开发成绩已经用于超参数选择，不能作为独立泛化估计；后续修订属于开发阶段适配，应保留最终测试隔离。
4. **样本小且重复相关。** 只有 3 个 draw，反馈重叠 5–7 张，模型 seed 与环境划分均只有一个。当前不报告显著性检验或泛化置信区间。
5. **基线尚未充分调优。** 初始头正则化、修复步数和 β 尚未系统检查；视觉与概念的维度、初始表现、正则化有效强度不同，偏置均被冻结。
6. **稀疏算法与优化预算。** 梯度贪心和阶段性 Adam 重置可能影响效果，参数更新次数相同不保证优化难度或计算预算完全相同；鲁棒目标非光滑且无收敛诊断。
7. **概念有效性未验证。** 文本相似度不等于可靠概念测量；词表含类别名称和 held-out 环境名称，不能归因于纯粹的解释信息。
8. **环境不是随机处理。** 自然上下文可能在姿态、遮挡、对象大小等维度不同，稀有上下文优先的互斥归属也会改变样本构成。本研究最多首先给出经验迁移证据，不能识别环境覆盖的因果效应。
9. **保持约束只是代理。** KL 保持 R 上的输出，不保证每个正确预测都保留，也不保证非目标组性能不降。当前 R 与开发集均来自允许环境。
10. **消融与第二数据集未完成。** 没有真实数据旋转、随机选列、去保持项和 k 消融结果；Waterbirds 也还没有模型结果。

当前最扎实的发现是一个**实验可行性瓶颈**和一个**开发阶段的收益—损害冲突**。它们可以指导协议修订，但不等于研究方法的最终负结果。

## 10. 后续实验方案（尚未执行）

### 10.1 先恢复可识别的覆盖比较

仅由现有错误计数可推导：B=4、q=1 时每类需 2 个错误，四个环境都可行；B=4、q=2 时每单元格需 1 个，六对环境都可行。B=4、q=4 需要每单元格 0.5 个，不符合当前严格平衡协议。上述是计数推导，不是已运行的新实验。

因此下一轮可把 **B=4、q=1 vs. q=2** 作为明确修订后的开发覆盖实验：轮换全部四个单环境与六个环境对，均匀汇总，先比较 M3/M4 与完整头基线。必须解释低预算范围与原 B=16/32/64 不同。

B=8 时，单环境只有 wall 可行，而两环境组合均可行；直接比较会把环境身份和覆盖数混在一起。可作为 wall 锚定的探索分析，但不能替代具有共同环境支持的主比较。若坚持更大预算，应按预先设定的样本量和任务难度标准重新设计，而非根据最终性能筛选“有利”任务。

### 10.2 增加固定的编辑强度网格

将已求得的 Δ 乘以 α∈{0,0.25,0.5,0.75,1}，形成 f_{αΔ}。所有方法采用相同 λ×α 搜索规模，α=0 明确对应 M0。检查预先声明的 0.5%/1%/2% 开发损害预算，展示完整曲线，不事后挑选最有利阈值。

### 10.3 验证解释与优化贡献

先在训练/开发数据抽检概念对齐；然后完成原坐标与正交旋转坐标的稀疏修复比较，固定变换后初始输出：c′=Qc，W′=WQᵀ。旋转后不重新逐维标准化。另做随机选列、λ=0、k∈{1,2,4,8}，并检查允许偏置更新的完整头基线。各消融的运行和调参预算均应披露。

### 10.4 正式评估与统计

冻结协议后采用至少五次反馈抽样和多个初始头 seed，样本允许时轮换 held-out 环境。方法比较使用相同初始模型、相同 F/R 和相同测试样本的配对差值；保留 seed、抽样、环境配置层级，避免把共享测试集上的所有运行当作独立证据。环境配置很少时分别展示，不作过宽推断。

最终报告环境宏平均迁移增益、非目标准确率变化与 BreakRate、预定义类别×环境 worst-group accuracy，并以可比损害下的迁移收益为主要判据。只有这一阶段完成后，才能回答 RQ1–RQ3。

## 11. 复现与工程状态

本地为 Windows、Python 3.10，项目 `.venv` 复用已有系统 PyTorch；已有记录为 torch 2.0.0+cu117、torchvision 0.15.1、open_clip_torch 2.24.0。依赖实际快照见 `requirements-lock.txt`，因此这不是一个完全独立于系统 Python 的可移植环境。CLIP 权重、数据、缓存与实验输出均在项目目录。

此前执行并通过六项协议检查：单环境 pooled/consistent 目标与修复一致；旋转保持初始 logits；反馈抽样无放回且拒绝不足预算；像素重复标签合并后隔离 held-out；视觉确认的近重复标签合并后隔离 held-out；BreakRate 使用初始正确样本作分母。这些测试覆盖关键逻辑，不是全部科学有效性的保证。本次整理只读取结果并生成报告，没有重新训练或重跑修复。

在项目根目录的复现顺序如下（最后一步会覆盖当前默认 pilot 输出，重跑前应另存已有结果）：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_splits.py
.\.venv\Scripts\python.exe scripts/cache_features.py --batch-size 8
.\.venv\Scripts\python.exe scripts/train_initial.py
.\.venv\Scripts\python.exe scripts/run_pilot.py --budget 16 --draws 3
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/build_full_report.py
```

注意 runner 的默认预算为 32，而本轮实际命令明确传入 16。`configs/pilot.json` 中保留 16/32/64 是为了可行性审计，并不表示这三个预算都已运行。

原结果保存了候选指标、反馈 ID、选列及优化轨迹摘要，但没有保存每个修复候选的完整 Δ 矩阵、每样本开发预测或精确运行时间。可从固定输入重跑，但当前文件不能直接用于逐样本修复预测审计；正式运行前应补齐这些输出。

@@SOURCES@@

## 附录 A. 全部分层样本数

@@SPLITS@@

## 附录 B. 全部 54 个修复候选

draw 编号 0/1/2。所有值均为开发集或反馈集统计，绝非最终测试。BreakRate 列以百分数表示；原始 JSON 存储的是 0–1 比例。

@@ALL@@

## 附录 C. 固定概念词表

@@CONCEPTS@@

## 附录 D. 完整性标识与报告生成

@@HASHES@@

报告表格与图像由 `scripts/build_full_report.py` 从保存的结果自动生成。候选数、范围标识、选模结果和关键计数设有断言；图表不读取最终测试预测。原始实验记录保留，完整报告不替代或覆盖原 pilot 输出。
'''

sources = '\n\n'.join([
    '本报告的数值证据：',
    '- '+link('初始模型分区审计','artifacts/initial/development_audit.csv'),
    '- '+link('全部修复候选原始 JSON','artifacts/pilot/development_results.json'),
    '- '+link('模型选择结果','artifacts/pilot/selected_configs.json'),
    '- '+link('反馈配置可行性','artifacts/initial/feedback_feasibility.json'),
    '- '+link('分区清单与审计','data/processed/metashift/split_audit.json'),
    '- '+link('概念配置','configs/concepts.json')+'；'+link('修复实现','repairlab/core.py'),
    '- '+link('项目运行说明','README.md')+'；'+link('首轮阶段记录','reports/2026-11-15-pilot.md'),
    '数据与实现来源（用于溯源，不是本报告的新实验结果）：',
    '- [MetaShift 作者仓库](https://github.com/Weixin-Liang/MetaShift)',
    '- [GQA 官方图像存储](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip)',
    '- [Waterbirds 原作者镜像](https://huggingface.co/datasets/pangwei/wilds-waterbirds)',
    '- [OpenCLIP 实现](https://github.com/mlfoundations/open_clip)',
    '原始 proposal 位于用户提供的 Downloads PDF；本报告只依据已有 proposal 和项目输出描述研究目标，不声称完成额外文献系统综述。'
])
replacements = {'INITIAL':initial_table,'FEAS':feas_table,'MEANS':mean_table,'ALL':all_table,
                'SPLITS':split_table,'EDITS':edit_table,'OVERLAP':overlap_table,'SOURCES':sources,
                'FEEDBACK_FIG':'![反馈错误数量](figures/feedback_availability.png)',
                'TRADEOFF_FIG':'![开发阶段收益与损害](figures/development_tradeoffs.png)',
                'CONCEPTS':table(['编号（从 0 开始）','概念'],list(enumerate(concepts))),
                'HASHES':table(['对象','SHA-256'],[[k,v] for k,v in provenance.items() if k.endswith('sha256')])}
for key,value in replacements.items():
    text=text.replace('@@'+key+'@@',value)
assert '@@' not in text
assert ROOT.as_posix() not in text
if ARGS.dry_run:
    print(f'DRY RUN OK: {len(text)} chars; {len(records)} candidates; relative links verified; no files written.')
else:
    report=OUT/'2026-11-17-full-experimental-report.md'
    report.write_text(text,encoding='utf-8')
    df.to_csv(OUT/'pilot_report_values.csv',index=False)
    inputs=['artifacts/pilot/development_results.json','artifacts/pilot/selected_configs.json',
            'artifacts/initial/development_audit.csv','data/processed/metashift/split_counts.csv']
    (OUT/'report_provenance.json').write_text(json.dumps({
        'report_date':'2026-11-17','scope':'saved development pilot only; no test scoring',
        'inputs':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in inputs},
        'candidate_count':len(records),'selected_repairs':0,
        'report_sha256':hashlib.sha256(report.read_bytes()).hexdigest()},indent=2),encoding='utf-8')
    print(f'Report: {report}')
    print(f'Characters: {len(text)}; candidates: {len(records)}; figures: 2')
