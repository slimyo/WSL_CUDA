# 求职总计划：2026-09 → 2027-11（日常实习 → 暑期实习 → 28 届秋招）

> 本文取代根目录旧 `TODO.md`（2026-05-30 版，RTX 2060 时代的 roadmap，已过时，仅留档）。
> 制定日期：2026-09-20。基于当时的事实：notebook 知识体系基本建成、cute 学习进行中、
> 项目零落地。**每次阶段切换时更新本文的 checklist，让它成为唯一的活动计划文件。**

---

## 0. 定盘信息（计划的输入约束）

| 项 | 内容 |
|---|---|
| 身份 | 硕士研二，**28 届**（2028 年毕业），明年（2027 秋）秋招 |
| 实习可用性 | **5 天/周 × 3 个月以上**（导师关见 §9 风险表，需提前沟通） |
| 地域 | 南京优先 + 高铁圈（上海/苏州/杭州，1~2h） |
| 岗位方向 | **算子 + 框架都投**：CUDA 算子/kernel、推理框架/服务 |
| 硬件 | 本机 RTX 2060 (SM75, WSL2)；远程 RTX 5070 Ti (sm_120, 16GB, Linux 原生 ncu) |
| 两个 offer 窗口 | **2026-11（主）/ 2027-02（备）** 日常实习 |

**贯穿全文的一句话：** 11 月的日常实习只是中期检查点，**2027 年春的暑期实习（可转正）才是
28 届的真正主战场**，2027 秋招收官。现在做的一切都是在为暑期实习攒筹码。

---

## 1. 现状盘点（2026-09-20）

### 已完成（资产）

| 资产 | 状态 | 面试价值 |
|---|---|---|
| notebook 00-25 + 99 章 | ✅ 建成（M0-M10 全覆盖，含 18 前沿/24 面试补充/25 框架外推） | 八股+白板推导的弹药库，超出多数同届竞争者 |
| triton/ 教程 6 篇 + 12 练习 | ✅ | M6 Triton L3 基础 |
| cutlass_cute/ C++ 4 篇 | ✅（8/28-9/7） | 读 FlashInfer/vLLM kernel 源码的桥 |
| cute_dsl/ Python DSL | 🔶 进行中（01-06 完成，07 FA 撰写中，见 §3） | 简历差异化：CuTe DSL + sm_120 新架构 |
| source_reading/ 四件套 | ✅ 框架级（vLLM/SGLang/FlashInfer/DeepSeek，README+精读路径） | 框架岗面试叙事，还需深读具体文件 |
| LeetCUDA submodule + 9 版 SGEMM 基础 | ✅ | 手写题题库 |

### 缺口（本计划要解决的）

1. **`src/projects/` 目录不存在**——P0-P5 全部停在计划书，零动手证据链。这是唯一致命短板。
2. 无开源 PR、无实习经历、无面试实战记录。
3. C++ 工程八股（研二硕士必考）无系统整理。

**结论：知识广度已够，问题全在"可验证的产出"。10 月是全计划的支点。**

---

## 2. 总时间线

```
2026-09-20 ──┬─ Phase 0  cute 收尾（10 天）
2026-10-01 ──┼─ Phase 1  项目冲刺月 ★全计划支点★（4 周出 3 个项目 + 简历 v1）
2026-11-01 ──┼─ Phase 2  第一波投递（日常实习，主窗口）
             │            ├─ 3A 拿到 offer → 入职 3 个月（11月中~2月中）
2026-12-01 ──┤            └─ 3B 没拿到   → 补强月（P5/P6/P7 + 面经盲区）
2027-02-01 ──┼─ Phase 3B' 第二波投递（2月下旬，避开春节 2/6 前后的冷淡期）
2027-02~05 ──┼─ Phase 4  暑期实习招聘 ★28届转正主通道★（提前批2-3月，正式批3-5月）
2027-05~08 ──┤            暑期实习入职 → 转正答辩
2027-06~11 ──┴─ Phase 5  秋招（提前批6-7月带转正offer保底，正式批8-10月）
```

---

## 3. Phase 0：cute 收尾（2026-09-20 → 09-30，剩 10 天）

`cute_dsl/` 现状：01-04 + 05_gemm_warpgroup + 05_atom_copy_mma + 06_TMA + 06_cp-sync 已写，
**07_flash_attention.md 撰写中（未 commit）**，07_autotuning/08/09 三篇偏薄，10_exercises 待收口。

| # | 任务 | 验收 |
|---|---|---|
| 1 | 收尾 `07_flash_attention.md`：对照 triton/04 逐段比对；远程 5070 Ti 跑通 ampere 版 FA 示例 | 骨架能默写（Q tile 外循环、K/V 内循环、两轮 gemm 夹 online softmax） |
| 2 | 快读补强 07_autotuning_aot / 08_debug_profiling / 09_framework_integration（每篇 ≤ 半天） | autotune 实跑一次 GEMM tile 扫描（为 10 月 W3 铺路） |
| 3 | `10_exercises.md` 补练习，**≥8/12 过**（GEMM/FA 相关优先） | 打勾留痕 |
| 4 | 文件收尾：`cute_dsl/00_README.md` 篇目表与实际文件对齐（05_atom_copy_mma / 06_TMA / 06_cp-sync / 07_flash_attention 的新编号）；commit 当前未提交改动（06_TMA.md、07_flash_attention.md、06_cp-sync.md）；TMA.html 决定入库或加 .gitignore | git status 干净 |
| 5 | `99_interview_cheatsheet.md` 增补 CuTe 条目（Layout 定义、TiledCopy/MMA、TMA、warp spec、两派 Blackwell） | 速查卡可背 |
| 6 | ROUTE.md M6 里 CuTe/CUTLASS 一项标注升级到 L2-L3 | — |

**并入 10 月（不单独排）**：`cute_cutlass_study_plan.md` 周 4-6 的 C++ CuTe HGEMM（≥60% cuBLAS）
与 CUTLASS 分层实操，作为 Phase 1 W3 项目内容执行。

**Phase 0 退出标准**：练习 ≥8/12；能口答"GeForce sm_120 = mma.sync+TMA+warp spec，
数据中心 sm_100a+ = tcgen05+TMEM，为什么分两派"；git 干净。

---

## 4. Phase 1：项目冲刺月（2026-10 全月）★全计划支点★

### 4.0 对 6 月版 P0-P5 计划的修订（评估结论）

| 旧计划（P0_overview.md，6 月版，按 2060 设计） | 评估 | 修订 |
|---|---|---|
| P1 Profiling 训练馆（独立 2 周） | 独立项目性价比低，时间不够 | **砍掉独立形态**：17 章 + ncu 检标清单作为方法论并入每个项目的验收 |
| P2 HGEMM：WMMA 为主，2060 上跑 | 2060 的 SM75 WMMA 不是卖点；远程机已就位 | **主战场移到远程 5070 Ti (sm_120)**：CuTe DSL/C++ 双轨，mma.sync + TMA + warp specialization 才是差异化故事 |
| P3 FlashAttention（Triton，4 周） | 面试最高频，保留但拆分 | **P3a Triton 版**（面试现场手写保底）+ **P3b CuTe DSL 版**（简历差异化） |
| P4 FlashDecoding + Paged KV | decode 是区分度所在，保留 | 压缩为 decode 专题：split-KV 必做，paged gather 可选（2060 可跑小规模） |
| P5 W4A16 dequant-GEMM | 重要但非首月必需 | 顺延到 Phase 3B（12-1 月补强月） |
| —（无） | 缺"开源参与"证据 | **新增 P6：开源 PR**（LeetCUDA 提 kernel / FlashInfer·vLLM 文档与小修，11-12 月穿插） |
| —（无） | 框架岗缺服务侧项目 | **新增 P7：极简 continuous batching + chunked prefill 模拟器**（纯 CPU，不占远程机，12-1 月） |

修订原则：面试在 11 月，只有 4 周，按 **简历可见度 × 面试可讲深度 ÷ 时间** 排序。

### 4.1 周计划

**W1（10/01-10/08）基建 + P3a：Triton FlashAttention**

| 任务 | 说明 | 验收 |
|---|---|---|
| `src/projects/common/` | timer.cuh（cudaEvent + warmup + 中位数）、verify.cuh（allclose，fp16 atol=rtol=1e-2）、bench.py（参数扫描出 CSV） | 后续所有项目复用 |
| Triton FA fwd 非 causal | 对照 triton/04 与 LeetCUDA `kernels/flash-attn/` | vs PyTorch SDPA 正确 + do_bench 数据 |
| Triton FA fwd causal | mask 处理 + 不规则块 | 同上；**能 30 分钟内白板重写** |
| 每日 30-45min | LeetCUDA 手写题序：softmax → rmsnorm → rope → layer-norm → warp reduce → warp scan | 每题一遍过 |

**W2（10/09-10/15）P3b：CuTe DSL FlashAttention（sm_120）**

| 任务 | 说明 | 验收 |
|---|---|---|
| 把 cute_dsl/07 的骨架变成可跑 kernel | 远程 5070 Ti，`CUTE_DSL_ARCH=sm_120` | vs SDPA allclose 通过 |
| 一轮 ncu | 记录到实验报告（P0 模板 §3） | 有截图/指标 |
| 可选加分 | KV 加载走 TMA（接 06_TMA 笔记） | 讲得清每步 layout |

定位说明：P3b **不要求性能超过 Triton 版**，要求"跑对 + 每一步 layout/atom 能讲清"——
面试价值在叙事（"我用 CuTe DSL 在 Blackwell GeForce 上实现 FA"），不在跑分。

**W3（10/16-10/22）P2：CuTe GEMM 演进链（主项目）**

| 版本 | 改动 | 目标 |
|---|---|---|
| v1 | naive tiled mma.sync（SM80 atom m16n8k16） | 正确性基线 |
| v2 | cp.async / TMA 多 stage 流水 | 隐藏 global→smem 延迟 |
| v3 | warp specialization（producer/consumer） | sm_120 官方路径，对照 `examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py` |
| 对照 | cuBLAS + CUTLASS device GEMM | 报告"达 cuBLAS __%" |

- 每版单独留文件（`kernel_v1/v2/v3...`）+ ncu 关键指标，**演进证据链是面试官要看的东西**。
- C++ CuTe HGEMM（study plan 周 4 任务）与 CUTLASS 五层拆解（周 5 任务）在这周一并做掉：
  同一套 tile 知识，DSL 写完换 C++ atom 再写一遍，CUTLASS 实例化换 epilogue 出数据。

**W4（10/23-10/31）P4 decode 专题 + 全局收口**

| 任务 | 说明 | 验收 |
|---|---|---|
| P4a split-KV FlashDecoding | 从 P3a 改造：KV 序列维切分 + partial softmax merge kernel | vs 朴素 decode attention 有加速数据 + nsys/ncu 图 |
| P4b paged KV gather（可选，砍单优先） | block table 非连续访存版 attention，本机 2060 小规模即可 | 能讲"我实现过 PagedAttention 取数路径" |
| 三份实验报告成型 | 按 P0_overview §3 模板（动机/版本表/瓶颈分析/距上限/踩坑） | notebook/projects/ 下 |
| **简历 v1（10/28 前）** | 见 §4.3 | 发给 2-3 个人要反馈 |

### 4.2 贯穿 10 月的固定节拍

```
每天：远程机项目 3-4h（上午头脑清醒时）→ LeetCUDA 手写 30-45min → 八股/源码 30min（轮换）
每周日：ROUTE.md 白板 10 题抽 3 道自测 + "2 分钟讲项目"录音一遍 + 本周报告补数据
C++ 八股穿插清单（研二硕士必考）：虚函数表 / 智能指针 / move 语义 / 内存对齐与布局 /
  多线程与锁 / STL 容器底层 —— 整理进 24 章或新开 26_cpp_interview.md
```

### 4.3 简历 v1 三条项目叙事草稿（数字做完回填）

1. 基于 Triton 与 CuTe DSL 双语言实现 FlashAttention forward（causal/non-causal），
   sm_120 上对照 PyTorch SDPA 验证正确性，用 Nsight Compute 归因瓶颈（带宽利用率 __%）。
2. CuTe (DSL/C++) HGEMM 演进链：naive tiled → TMA 多 stage → warp specialization，
   达 cuBLAS __%，逐版本 ncu 指标留档，能解释每步瓶颈迁移。
3. FlashDecoding (split-KV) decode kernel +（可选）paged KV 非连续 gather，
   对比朴素 decode attention 提速 __×，配 nsys 时间线图。

技能行：CUDA / CUTLASS·CuTe(含 Python DSL) / Triton / C++ / PyTorch / ncu·nsys 调优。

---

## 5. Phase 2：第一波投递（2026-11）

### 5.1 投递清单（投前逐条核实 JD 时效）

**南京本地（主目标）：**

| 公司/团队 | 说明 | 渠道 |
|---|---|---|
| 华为 昇腾计算 / CANN（含南京研究所） | 算子开发与适配、性能/精度调优实习常年在招；**华为明确无内推实习、无远程实习，只走官网**；本地特殊通道：[南大 CANN 创新实训基地](https://is.nju.edu.cn)、[南理工 CANN 算子挑战赛](https://zs.njust.edu.cn)——若学校对口务必参加 | [career.huawei.com](https://career.huawei.com)（搜"计算产品线/昇腾"，地点筛南京；计算产品线实习生岗位已上线） |
| 中兴微电子 | 算力芯片软件栈/算子方向 | 官网 + BOSS |
| 后摩智能 | 总部南京，存算一体 NPU（智驾芯片 256TOPS），编译器/算子岗技能对口；累计融资十余亿、2026 年仍在运营，**投前查最新 JD 核实** | 官网/BOSS |
| 芯华章 X-EPIC | 南京，EDA 编译器/仿真，C++/编译器技能迁移，算保底选项 | 官网 |
| 旷视南京研发中心 | 搜索结果提到南京有研发中心，岗位需核实 | BOSS 核实 |

**高铁圈 1~2h（重点扩充面）：**

- **上海**：燧原、壁仞、沐曦、天数智芯、曦智、商汤大装置、字节上海（AI Infra 团队）
- **苏州**：微软 STCA（系统与 AI infra 方向）
- **杭州**：阿里 PAI/通义

**大厂日常实习（若接受异地驻场 3 个月，选择面最大）：**

- 字节 AML（北京/上海，日常实习常年开放；JD 标"27 届优先"别被吓住，日常实习 28 届可投，
  见 [字节 AI Infra 实习 JD 示例](https://jobs.bytedance.com)）
- 腾讯混元/TEG、百度、蚂蚁、快手同口径

> **届别口径提醒**：日常实习一般不卡届；标注"20XX 校招/暑期"的岗位是特定届的校招通道
> （如[阿里云 2027 校招实习](https://fjrclh.fzu.edu.cn)面向 27 届），28 届的主通道是
> **2027 年春的"2028 届暑期实习"**（见 §7），别投错池子。

### 5.2 节奏与制度

- 11 月第 1 周集中投 **15-25 家**（简历 10/28 定稿是前提）；BOSS/牛客/实习僧 + 学长学姐内推（华为除外）。
- 每周日复盘：投递/回复/约面/挂率，哪类岗回复高就加重；每场面试后 24h 内把被问倒的题
  写进 `24_nv_interview_supplement.md`，形成个人面经库。
- 每周保持 2-3 道 LeetCUDA 手写（面试前 3 天：99 速查卡 + 24 章 + 对口项目报告过一遍）。

### 5.3 面试考点 → 笔记映射（备考时按此索引）

| 考点 | 笔记 |
|---|---|
| 白板推导（roofline/online softmax/FA v1-v4/KV cache 公式/MLA/P-D 分离） | ROUTE.md 白板 10 题、10/11/12/13 章、99 速查卡 |
| 现场手写 kernel | triton/04、LeetCUDA 题序（softmax/rmsnorm/rope/reduce/scan）、P3a |
| 项目深挖（"怎么知道瓶颈在哪/为什么这步有效"） | 三个项目实验报告的 ncu 证据链 |
| 源码三问（vLLM scheduler+PagedAttention / SGLang radix / FlashInfer kernel） | source_reading/ 各 README 的"面试追问"节 |
| C++ 八股 | §4.2 穿插清单 + 26 章（新开） |
| cutlass/cute 选型（白板题 7） | cute_dsl/00 §3 心智对照、cutlass_cute/04 |

---

## 6. Phase 3：12 月-2 月的分支

### 3A：拿到 offer（期望路径）

- 11 月中入职，**5 天 × 3 个月**（约至 2 月中）。
- 实习目标（按优先级）：① 出一个**可写进简历的产出**（哪怕小：修一个 kernel、一次调优、
  一份 benchmark 报告）；② 攒一段能讲的工程协作叙事（code review/CI/联调）；
  ③ 摸清该方向的真实工作内容，校准秋招投递目标。
- **在职不停步**：2-3 月在职投暑期实习（§7），请 mentor 写评价/推荐是最好的筹码。
- 3 个月节点评估：转长期日常 or 回校全力冲暑期实习提前批。

### 3B：没拿到（兜底路径）

12 月-1 月为补强月（注意 12 月底-1 月中有期末考试周，12 月上旬抓紧）：

| 任务 | 内容 | 价值 |
|---|---|---|
| P5 W4A16 dequant-GEMM | Triton fused dequant kernel，对照 15 章 + LeetCUDA 量化参考 | 量化 × fusion 一举打通，算子岗高频 |
| P6 开源 PR | LeetCUDA 提一个自己写的 kernel；或 FlashInfer/vLLM 文档纠错起步找小 issue | 简历"开源参与"实锤 |
| P7 调度模拟器 | 纯 Python mock 延迟模型：continuous batching + chunked prefill 的 TPOT 分布对比图 | 框架岗核心叙事，不占 GPU |
| 面经盲区 | 牛客搜"AI infra 实习面经"，每周精读 3 篇，补进 24 章 | 修正 3B 的失败归因 |
| 第二波投递 | **2 月下旬**（春节 2027-02-06，1 月下-2 月中招聘冷淡期别空耗） | 与暑期实习提前批衔接 |

---

## 7. Phase 4：2027 春 暑期实习 ★28 届转正主通道★

- **提前批 2-3 月开**（字节/阿里/腾讯惯例），正式批 3-5 月；目标 Tier-1：字节 AML、
  阿里通义/PAI、腾讯混元、华为诺亚/昇腾。
- 届时简历应有：**一段日常实习 + 3-4 个项目（证据链）+ 开源 PR**——正好是本计划 11 月前的
  全部产出 + Phase 3 的增量。
- 2 月起把 99 速查卡 + ROUTE 白板 10 题 + 项目报告过三轮（每两周一轮）。
- 5-8 月入职暑期实习，**转正答辩是秋招的保底 offer**。

---

## 8. Phase 5：2027 秋招（6-11 月）

- 6-7 月提前批（手里有转正 offer 谈判从容）；8-10 月正式批；11 月收官。
- 届时全部资产：两段实习 + notebook 体系 + 项目 + PR。本计划不再展开，届时另立文件。

---

## 9. 风险与预案

| 风险 | 预案 |
|---|---|
| **导师关**（5 天/周实习需导师点头，研二最大不确定性） | **9 月内就沟通**，话术：方向相关（AI 系统即是科研基础设施）+ 秋招需要实习经历；若被卡降至 4 天/周，地域收缩回南京本地+远程可选项 |
| 远程 5070 Ti 断连/环境坏 | 本机 2060 可跑：Triton 全部 + CuTe 01-04 + 小规模正确性验证；远程只承担 sm_120 大规模 bench，报告标注机器即可 |
| 10 月项目延期 | 砍序（先砍后保）：P4b → P3b → P2v3 → P2v2 → **P3a 与 W1 基建不许砍** |
| 11 月 offer 落空 | Phase 3B 兜底，不影响 §7 主线；失败归因写进周复盘（简历问题/深度问题/渠道问题分别对症） |
| 南京 HC 稀薄 | 高铁圈是设计内的兜底（§5.1 第二档），不是退而求其次 |
| 春节冷淡期（2027-02-06） | 1 月下-2 月中用来补强不投递，2 月下旬集中第二波 |
| 信息时效 | §5.1 公司清单为 2026-09 检索快照，投前逐一核实 JD 是否在招 |

---

## 10. 里程碑 checklist

- [ ] **09-30**：cute_dsl 收尾（练习 ≥8/12、07 FA 完成、git 干净、README 篇目对齐）
- [ ] **10-08**：common/ 基建 + Triton FA（causal+非 causal）跑通有数据
- [ ] **10-15**：CuTe DSL FA 在 sm_120 跑对 + ncu 一轮
- [ ] **10-22**：CuTe GEMM v1→v3 演进链 + cuBLAS 对照 + CUTLASS 分层实操
- [ ] **10-28**：简历 v1 定稿（发出去要反馈）
- [ ] **10-31**：三份实验报告成型；投递档案（BOSS/牛客/实习僧/官网）建好
- [ ] **11-07**：第一波 15-25 家投完
- [ ] **11-30**：≥3 场面试完成；个人面经库（24 章增补）≥10 条
- [ ] **11-30 分支**：offer → 入职；无 offer → 3B 补强月启动
- [ ] **2027-01-31**：3A 有可写简历的实习产出 / 3B 完成 P5+P6+P7
- [ ] **2027-03-31**：暑期实习投递完成 ≥80%（提前批全投）
- [ ] **2027-05-31**：暑期实习 offer 到手
- [ ] **2027-11**：秋招收官

---

## 附：本计划与既有文件的关系

- `TODO.md`（根目录）：2026-05-30 旧版 roadmap，**已被本文取代**，不再维护。
- `notebook/projects/P0-P5`：项目计划书，**执行细节以本文 §4 修订版为准**（P1 并入、P2/P3 升级 sm_120、P5 顺延）。
- `notebook/cute_cutlass_study_plan.md`：周 4-6 并入本文 §4 W3。
- `notebook/ROUTE.md`：知识地图不变，仍是八股/白板备考的总索引。
