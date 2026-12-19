# 独立验收工具修复与 logits 路径诊断

日期：2026-11-18。本任务未训练、未读取或计算最终测试预测，未修改训练代码、既有产物、页面模块或README。**不是全部验收通过**：NumPy跨后端原阈值检查仍失败，明确保留总退出码1。

## 1. 修改及只读约定

仅新增：
- `scripts/verify_development_v2.py`
- `scripts/verify_concept_alignment.py`
- `repairlab/verification.py`
- `tests/test_verification_tools.py`
- 本报告。

新工具不导入runner、训练实现或旧验证脚本。独立实现整数指标、宏平均增益、BreakRate、选择/tie及材料采样核对。分项使用异常隔离收集结果：一项失败不阻断其他安全检查；任何失败使总exit=1。JSON仅使用字符串键，层别计数表示为记录列表，不使用tuple作为JSON key。

默认只读stdout，CLI禁用字节码写入；不创建验证文件。仅显式 `--evidence-dir` 才创建 `artifacts/verification/` 下新的独占目录，既有目录硬拒绝，不覆盖历史证据。

本次唯一证据根目录：

`artifacts/verification/run-3959c69369f34ea9a36016b7f6f18682/`

其中 `development/result.json`、`alignment/result.json` 是结构化结果；`commands.json` 保存实际命令/退出码/时间，两个stdout/stderr日志保存在证据根目录。未执行原 `private/verify_materials.py`。

## 2. 实际命令与退出码

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_verification_tools.py -v
# EXIT=0；5 tests，0.040秒

.\.venv\Scripts\python.exe -B scripts/verify_development_v2.py --run artifacts/development_v2/seed0-20261118-full-8dbd26111b8640c99d3cf75c9f218b46 --evidence-dir artifacts/verification/run-3959c69369f34ea9a36016b7f6f18682/development
# EXIT=1；107.75547560001723秒，唯一失败项为 numpy_original_1e-6

.\.venv\Scripts\python.exe -B scripts/verify_concept_alignment.py --run artifacts/concept_alignment/run-929805dc7c354e74828ee539cb1a6e48 --evidence-dir artifacts/verification/run-3959c69369f34ea9a36016b7f6f18682/alignment
# EXIT=0；6.71160429995507秒
```

两个真实验证子进程均同步执行，各设置300秒上限，没有超时、训练或失败后放宽阈值重跑。外层证据收集器完成记录；应以其 `commands.json` 中子进程退出码为准，不能把收集器完成当作两个子命令均成功。

合成测试验证：默认stdout不改文件且可重复、证据目录独占保护、失败结果exit非零、分项失败不短路、原1e-6数值失败的candidate/坐标/两值证据、独立指标及完整tie/M0规则。

## 3. 完整矩阵分项结果

| 检查 | 结果 |
|---|---|
| 当前输入哈希、归档代码快照哈希 | 6项输入、7项归档代码通过 |
| 计数 | 690 fits / 3100 scores / 250 selections / 50 blocks通过 |
| 分区及ID顺序 | 2466行，仅train/feedback_pool/reference/dev；保存标签/环境与manifest一致 |
| 有限性、alpha0 | 全3100候选数值有限；850个alpha0精确M0、Delta/bias均零 |
| 指标 | 3100候选全部保存scope指标及dev独立复算通过 |
| 选择 | 250项独立复算通过，含完整Delta范数、正增益/≤1%门与tie |
| Torch同算序重建 | 全3100候选、15289200元素精确相等，最大绝对差0 |
| NumPy同代数表达式重建 | **780候选、2808元素超出原阈值，失败**；全局最大绝对差7.62939453125e-6 |

两种后端重建相对保存预测均为0个argmax差异。所有候选中最小保存二分类margin为 `1.430511474609375e-6`，因此不应推广声称任意数值扰动都不会改变预测。

## 4. 数值根因证据

### 逐层排除

1. 当前raw特征、mean、scale、标准化X均为float32；两表示X均为C-contiguous。先cast再标准化与原dtype直接标准化在本输入上逐元素相等，最大差0。
2. X指纹：
   - concepts：`94328e9629f1dfd748d19f2d32802838f715e6ee8fa6ed468b88f3a17bf32723`
   - visual：`b8543d109ebc0f390e53342d481db5f29b5632ca70c5703b69162396724d0341`
3. 输入初始head与运行保存head逐元素相等；Torch重算两初始logits最大差0。
4. 每个候选保存的scaled Delta/bias与 `alpha*fitted_delta` 精确相等；NumPy与Torch将相同scaled Delta加回初始head后的weight/bias也精确相等。
5. 固定以上同一X和同一head，执行原runner的 `Torch X @ weight.T + bias`，全部候选逐元素复现保存logits。切换为NumPy相同代数表达式则出现超差；不是仅凭误差量级猜测舍入。

当前构建信息：Python3.10.10、NumPy1.24.2（OpenBLAS ILP64）、Torch2.0.0+cu117（CPU/MKL2020.0.2、AVX2）、Torch4线程。完整构建文本保存在数值诊断runtime字段。

### 可复现的具体失败

`s0-c00-d00-concept_sparse_pooled-p00-a03`：

- 4932元素中1个超差；该候选最大绝对差 `2.86102294921875e-6`。
- 超差坐标 `[2373,1]`：
  - NumPy重建 `0.15187205374240875`
  - 保存值 `0.1518704891204834`
  - 绝对差 `1.564621925354004e-6`
  - 原容差允许 `1.1518704891204834e-6`
- 对同一head，Torch原算序最大差0。
- NumPy C/F布局变体仍1元素超差；因此仅改内存布局不能消除此例。
- 将代数改为 `base_logits + X@Delta.T + bias_delta`，NumPy有9元素超差，Torch也有1元素超差；**该代数改写不是原runner算序的替代品**。
- 全部argmax不变；此失败行的保存margin为 `0.30441200733184814`。

另一个无编辑反例 `s0-c00-d00-M0_visual` 在NumPy路径已有4元素超差、最大差4.76837158203125e-6，而Torch重建精确相等；因此当前可复现差异不需要Delta往返才能出现。

**可支持的定位：** 当前环境中，固定float32输入、head和代数式，NumPy/OpenBLAS与Torch/MKL计算路径不同足以复现差异；原Torch算序完整复现保存产物，未发现候选保存/重建损坏证据。不能进一步断言某条具体底层归约/FMA指令是唯一原因。

**仍未知：** 此前临时验收脚本未定位，不能证明它的每项实现与本NumPy路径相同，尽管已复现其描述的1/4932及2.861023e-6特征。原运行未保存历史库构建信息，当前匹配不能补证当时二进制身份；原seed provenance缺口亦未改变。

原 `rtol=atol=1e-6` 完全保留。NumPy跨后端失败独立报告并触发总exit=1，不因Torch通过而静默改判成功。证据记录各后端全量汇总、前12个失败候选的坐标/两值（每候选最多3例），以及前6个失败候选的布局/算序比较；不是所有2808个坐标的完整清单。

## 5. 材料独立只读验收

通过：
- 4项当前输入哈希、3项导出时归档代码快照哈希；
- 先剔除非train/dev后独立重做64概念、384配对，计划精确一致；
- 概念内去重、每split先top后剩余池随机、固定seed及tie；
- 292个完整图像副本的原始哈希；
- 两份384项的pair ID、概念、相对图片路径、HTML顺序/图片目标、枚举选项和空白CSV schema；
- 盲评HTML禁止来源/分数/层别等字段，未链接private；
- 完成标记仍为待人工，0已填写、0训练、0测试预测。

当前 `repairlab/concept_alignment.py` 及其测试与旧材料导出快照已不同，工具记录为 `working_code_matches_export=false`，不将其他Worker的新修改误判为历史导出文件损坏。归档本身匹配。这不代表新页面安全修复已应用到旧材料。

**未认证：** 浏览器实际布局/文件下载、旧页面CSV公式注入修复、Blob URL行为及其他Worker的新版本。结构验收通过不是页面安全证书；没有启动服务或执行旧有写入脚本。人工标注仍为空，不能声称语义验证完成。

## 6. 交接

新工具消除了旧验证脚本的重复写文件及tuple-key JSON问题，补齐250选择和同后端全量logits证据。建议Tester/Critic独立审查新工具及本次证据；如采用原Torch路径作为产物重建验收，应明确将跨后端一致性设为单独的已知未通过项，而非放宽阈值。涉及正式冻结的验收口径须另行书面决定。
