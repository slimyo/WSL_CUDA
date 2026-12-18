# 第 9 章（上）：形式化验证基础（Ch09-A）

> **写作位次**：第 9a 篇（第四阶段：进阶研究方法｜形式化验证基础篇）
> **读者假设**：面向熟悉 CUDA/C++/Python 但**尚未系统学习 Lean、SMT 或程序语言理论（PL）**的读者，用 GPU 工程师熟悉的代码与 **RMSNorm** 平方和循环，从零讲清形式化验证的 10 个核心基石，为下篇（Ch09-B：TensorLean 等 GPU 形式化验证系统）扫清全部概念障碍。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

在 Ch07 中我们看到，哪怕加上多分布对拍、变异测试和 `compute-sanitizer`，动态测试依然存在一道物理天花板：**它只能“证伪”（在已测的输入和调度下找到 bug），永远无法“证真”（保证所有合法输入和所有数千线程交错顺序下都绝无 bug）**。例如，某个只在特定 warp 调度顺序或某个奇异 shape 下才会触发的共享内存数据竞争，可能跑一万次测试都不复现，上线后却酿成静默精度损坏。

**形式化验证（Formal Verification）**的目标是用数学逻辑对“所有合法输入与所有合法并发调度”给出一次性严格证明。但许多 GPU 工程师一翻开 `TensorLean`、`KCert` 或 `LARK` 的论文，立刻被满纸的 *Hoare Triple*、*SMT*、*Loop Invariant*、*Lean 4*、*TCB* 劝退。

**本章解决的核心问题**：零基础、无废话地把形式化验证的 10 个核心概念（Specification、Pre/Postconditions、Hoare Logic、Symbolic Execution、SMT、Loop Invariant、Equivalence Checking、Translation Validation、Lean 4、TCB）讲透，并手把手推演一个 **RMSNorm 平方和循环的不变量证明**。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch07（Kernel Contract 与动态验证局限）；会写基础 C++/CUDA 循环。**零 PL/SMT/Lean 前置要求**。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能用 Hoare 三元组 $\{P\}\ C\ \{Q\}$ 和循环不变量（Loop Invariant）为一个简单累加循环写出完整的部分正确性与终止性证明义务（Proof Obligations）。
  2. 能清晰解释 **符号执行 + SMT 求解器（自动化强、易状态爆炸）** 与 **交互式定理证明器 Lean 4 / Rocq（内核极小可信、证明搜索难）** 的本质互补关系。
  3. 能区分 **等价性检查（Equivalence Checking）**、**翻译验证（Translation Validation，如 Alive2）** 与 **验证编译器（Verified Compiler，如 CompCert / KCert）** 三种范式。
  4. **核心实战能力**：读任何一篇形式化验证论文时，能第一时间精准识别它的 **TCB（可信计算基）** 以及三态输出（`VERIFIED` / `REFUTED` / `UNKNOWN`），绝不把“超时证不出”误当成“代码有 bug”。

---

## 3. 技术背景与演进

1. **公理化语义与逻辑验证奠基（1969–2000s）**：Hoare（1969）提出霍尔逻辑（Hoare Logic），把“程序是否正确”转化为数学逻辑命题的推导；随后 SMT（Satisfiability Modulo Theories）求解器（如微软 Z3、CVC5）的工程突破，使自动化软件验证与符号执行得以规模化落地。
2. **编译器验证双雄（2006–2021）**：
   - **Verified Compiler（事前验证编译器）**：Leroy 的 **CompCert** 在 Coq（现称 Rocq）中一次性证明了 C 编译器各阶段保持语义，代价是工程量巨大且只覆盖固定优化集合；
   - **Translation Validation（事后翻译验证）**：Lopes 等人的 **Alive2**（PLDI 2021）用有界 SMT 验证每次 LLVM IR 优化变换是否等价，无需重写编译器，成功抓出大量真实 LLVM 编译器 bug。
3. **AI 时代的证明自动化与 Lean 4 崛起（2023–2026）**：**Lean 4** 凭借现代编程体验、高效内核与活跃数学库（Mathlib）成为 AI 辅助定理证明的首选平台。核心洞见在于：**让不受信的 LLM/SMT 去做困难的“证明搜索”，但把最终裁判权交给极小、绝对可信的 Lean 4 类型检查内核（Proof Checker）**——这正是 2026 年 `Lachesis`、`TensorLean`、`LARK`、`VeriTile` 爆发的底层逻辑。

---

## 4. 核心概念与底层机制（10 大基石逐一拆解）

### 4.1 Specification（规约）与 Preconditions / Postconditions（前置/后置条件）
- **规约（Specification）**：用无歧义的数学公式定义“程序**应该**算什么”，而不关心它**怎么**算。例如 RMSNorm 的高层张量规约就是 $y_{r,c} = \frac{x_{r,c}}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_{r,j}^2 + \epsilon}} \cdot w_c$。
- **前置条件（Precondition $P$）**：调用程序前输入必须满足的合法域假设（对应 Ch07 的 Kernel Contract 输入域，如 `D >= 1`, `x` 指针非空且内存不与 `y` 重叠）。
- **后置条件（Postcondition $Q$）**：程序终止后输出与内存必须满足的性质（如 `y` 满足上述公式或在 `atol/rtol` 误差界内，且 `x` 未被篡改）。

### 4.2 Hoare Logic（霍尔逻辑）与 Loop Invariant（循环不变量）
霍尔三元组写作：
$$\{P\}\ C\ \{Q\}$$
读作：“如果在执行代码 $C$ 之前前置条件 $P$ 成立，且 $C$ 能够终止，那么执行完 $C$ 之后后置条件 $Q$ 必然成立”（称**部分正确性**；若再额外证明 $C$ 必然终止，则称**完全正确性 Total Correctness**）。

**为什么循环最难证？** 顺序语句和 `if/else` 只有有限条路径，但 `for (int i = 0; i < D; ++i)` 在符号化未知长度 $D$ 下有任意多次迭代，无法展开穷举。解法就是找到一个**循环不变量（Loop Invariant）$I$**——一条在循环的**每一步都恒成立**的数学关系，并通过三步数学归纳法（即三条**证明义务 Proof Obligations**）一次性覆盖任意大的 $D$：
1. **初始化（Initialization）**：进入循环前，$P \implies I$；
2. **保持性（Preservation / Maintenance）**：若循环开始时 $I$ 且循环条件 $B$ 成立，执行一次循环体后 $I$ 依然成立：$\{I \land B\}\ \text{body}\ \{I\}$；
3. **推出后置条件（Exit / Postcondition）**：循环结束时（$I \land \neg B$ 成立），能直接推导出最终目标 $Q$：$I \land \neg B \implies Q$。
*(若要证**终止性**，还需构造一个有下界的非负整数量——**循环变体 Variant / Ranking Function**，如 $V = D - i \ge 0$，证明每次迭代 $V$ 严格递减。)*

### 4.3 Symbolic Execution（符号执行）与 SMT（可满足性模理论求解器）
- **符号执行**：普通测试把具体数字 `x = [1.5, -2.0]` 喂给程序；符号执行把抽象符号 `X[0], X[1]` 喂给程序，沿每条分支收集**路径条件（Path Condition）**与**符号输出表达式**。
- **SMT（Satisfiability Modulo Theories，如 Z3、CVC5）**：自动判定一阶逻辑公式（结合整数算术、位向量 Bit-Vector、数组理论 Array、实数/浮点理论）**是否存在一组赋值使其为真（SAT）**。
- **如何用 SMT 证程序正确（反证法）**：想证明“对所有输入，$P \implies Q$ 恒成立”，等价于问 SMT 求解器：“是否存在**反例**使 $P \land \neg Q$ 成立？”
  - 若 SMT 返回 **`UNSAT`（无解）**：反例不存在 $\implies$ **严格数学证明通过（`VERIFIED`）**；
  - 若 SMT 返回 **`SAT`（有解）**：求解器直接吐出那组让程序出错的具体输入 $\implies$ **抓到铁证反例（`REFUTED`）**；
  - 若 SMT 超时或公式超出可判定理论（如非线性浮点/大规模循环）返回 **`UNKNOWN`**：**绝不能当成有 bug，只代表验证器能力不足或超时！**

### 4.4 Equivalence Checking（等价性检查）与 Translation Validation（翻译验证）
- **Equivalence Checking**：直接证明两个程序（例如高层参考 `ref` 与底层优化 `cand`）对所有合法输入产生相同（或有界误差内）输出。
- **Translation Validation（如 Alive2 `[C8]`）**：专门用于检查编译器/Agent 的某一次代码变换（Transformation）$P_{\text{before}} \to P_{\text{after}}$ 是否语义等价。对 GPU Kernel Agent 尤其有启发：每次 Agent 对 RMSNorm 做一个局部改写（如循环展开、标量改 `float4`），如果能验证这次局部改写保语义，就能把大问题拆小。

### 4.5 Lean 4 基础与 Trusted Computing Base（TCB，可信计算基）
- **Lean 4 是什么？** 既是一门函数式编程语言，也是一个基于**依赖类型理论（Dependent Type Theory）**的交互式定理证明器。根据 **Curry-Howard 对应**：**数学命题 = 类型（Type），数学证明 = 构造出该类型的一个程序项（Term）**。
- **为什么 Lean 4 能与不受信的 LLM/SMT 完美配合？**
  - **证明构造（Proof Search）**极难，可以交给人类、SMT 求解器或 LLM Agent 随便试错；
  - **证明检查（Proof Checking）**极简且确定——Lean 4 的核心类型检查内核（Kernel）只有极少量代码，任何声称证完的证明必须通过内核的逐条逻辑检查。因此即使 LLM 满嘴胡言，也**绝不可能伪造出一个能骗过 Lean 4 内核的假证明**！
- **TCB（Trusted Computing Base，可信计算基）**：没有“零假设”的绝对证明。TCB 是指**“你未去证明、但整个证明结论依赖其绝对正确”的最小组件集合**。例如在 PTX 层用 Lean 4 证明一个 GPU kernel 时，TCB 包括：① Lean 4 内核；② 人工/测试校准的 PTX 形式化语义模型（如 Lachesis）是否忠实于真实硅片；③ 人类写的张量规约本身没写错；④ NVIDIA 闭源 `ptxas` 编译器（PTX → SASS）与物理 GPU 硬件本身没有 bug。

---

## 5. 数学公式、必要推导与小型手算示例（RMSNorm 平方和循环证明）

`[教学示例]` 下面不跳任何一步，完整演示如何用 **Hoare 逻辑 + 循环不变量 + SMT 反证法** 证明 RMSNorm 第一阶段“求行平方和”的标量循环完全正确：

```c
// 前置条件 P: D >= 1 且 x[0..D-1] 为合法可读实数数组（先在精确实数域建模）
float sum_sq = 0.0;
int i = 0;
while (i < D) {
    sum_sq = sum_sq + x[i] * x[i];
    i = i + 1;
}
// 后置条件 Q: sum_sq == sum_{j=0}^{D-1} x[j]^2
```

1. **构造循环不变量 $I$ 与终止变体 $V$**：
   $$I(i, \text{sum\_sq}) \equiv \left(0 \le i \le D\right) \;\land\; \left(\text{sum\_sq} = \sum_{j=0}^{i-1} x[j]^2\right), \qquad V(i) = D - i$$
2. **验证 4 条证明义务（Proof Obligations）**：
   - **PO1（初始化）**：循环前 `i = 0, sum_sq = 0`。因 $D \ge 1$，有 $0 \le 0 \le D$ 且空求和 $\sum_{j=0}^{-1} x[j]^2 = 0 = \text{sum\_sq}$ $\implies$ $I$ 成立 ✓。
   - **PO2（保持性）**：设循环体前 $I(i, \text{sum\_sq})$ 且 $i < D$ 成立。执行 `sum_sq' = sum_sq + x[i]^2`, `i' = i + 1` 后：
     - 因 $i < D$（整数），有 $i + 1 \le D \implies 0 \le i' \le D$；
     - $\text{sum\_sq}' = \sum_{j=0}^{i-1} x[j]^2 + x[i]^2 = \sum_{j=0}^{i'-1} x[j]^2$ $\implies$ $I(i', \text{sum\_sq}')$ 成立 ✓。
   - **PO3（退出推出后置条件）**：退出循环时 $I \land \neg(i < D)$，即 $(0 \le i \le D) \land (i \ge D) \implies i = D$。代入 $I$ 得 $\text{sum\_sq} = \sum_{j=0}^{D-1} x[j]^2$，恰为后置条件 $Q$ ✓。
   - **PO4（终止性）**：循环条件 $i < D \implies V(i) = D - i > 0$；每次迭代 $V(i') = D - (i + 1) = V(i) - 1 < V(i)$，严格递减且有下界 0，故循环必然在 $D$ 步内终止 ✓。
3. **直觉延伸到 GPU 并行难点**：上面 4 步之所以轻松，是因为只有 1 个线程且用实数算术。到了真实 GPU kernel，立刻冒出三大爆炸源——① 数千线程并发读写（`happens-before` 与数据竞争）；② 硬件 IEEE-754 浮点舍入（$a + b$ 不满足结合律）；③ 异步拷贝 TMA / `mbarrier` / Tensor Core `wgmma`。**Ch09-B 要讲的 GPUVerify、Faial、TensorLean、KCert，本质上全都是为了攻克这三大爆炸源！**

---

## 6. 系统架构、数据流与伪代码

### 6.1 现代混合形式化验证引擎的通用三态架构

```mermaid
flowchart LR
    Src["待验证程序\n(PTX / MLIR / Triton)"] --> FE["前端语义提升\n转为逻辑 IR + 收集证明义务 PO"]
    Spec["数学规约 Spec\n(Pre P, Post Q, 误差界)"] --> FE
    FE --> Solver{"证明引擎\nSMT (Z3/CVC5) / Lean 4 / Rocq"}
    Solver -->|"UNSAT / 内核类型检查通过"| V["VERIFIED\n(在 TCB 假设下数学成立)"]
    Solver -->|"SAT 吐出具体反例输入"| R["REFUTED\n(确凿 Bug + 反例回传 Agent)"]
    Solver -->|"超时 / 缺循环不变量 / 特性不支持"| U["UNKNOWN\n(严禁判错！转动态测试或加 Hints)"]
```

---

## 7. 代表论文与经典奠基分析

- **Alive2**（Lopes et al., PLDI 2021）：`[论文方法]` 面向 LLVM IR 的有界翻译验证器，把每条优化前后的 IR 编码成 SMT 公式（显式建模 LLVM `poison`/`undef` 未定义行为语义），在秒级内自动验证编译器 pass 并发现大量上游 LLVM bug。
- **Lean 4**：微软研究院与 Lean 社区开发的开源定理证明器与函数式语言（[lean-lang.org](https://lean-lang.org/)），是 2026 年 `Lachesis`、`TensorLean`、`LARK`、`VeriTile` 共同采用的底层证明检查内核。

---

## 8. 失败条件、适用边界与常见误区

1. **最致命误区：把 `UNKNOWN`（验证超时、缺少规约或不支持某指令）直接当成程序有 Bug！**
   - *后果*：若把形式化验证接入 Agent 搜索循环时把 `UNKNOWN` 判成 `FAIL` 丢弃候选，会大量误杀最激进、最有价值的复杂优化（例如用了最新 Tensor Core 流水线的正确 kernel）。**铁律**：只有拿到确凿反例（`REFUTED`）或违反静态必错规则时才能判错；`UNKNOWN` 必须降级交由动态漏斗（Ch07）评估，并在日志中如实标记“未获形式化认证”。
2. **误区 2：忽视 TCB 宣称“100% 绝对无错”**
   - 任何形式化证明都只在 TCB 成立的前提下有效；若你给 RMSNorm 写的规约自己把 `eps` 写漏了，Lean 4 会忠实地“证明”一个漏掉 `eps` 的错误 kernel 满足你的错误规约。

---

## 9. Takeaways

- **动态测试证伪，形式化验证证真**，但证明结论永远附带 **TCB（可信计算基）**。
- **Hoare 三元组 + 循环不变量** 用 4 条有限证明义务（初始化、保持性、退出、终止变体）一次性覆盖任意大小的循环 $D$。
- **SMT 擅长自动化反例搜索，Lean 4 / Rocq 擅长以极小内核绝对可信地检查复杂证明**；现代系统把二者与 LLM 证明搜索结合。
- **永远严格区分三态输出**：`VERIFIED`、`REFUTED`、`UNKNOWN`，绝不把 `UNKNOWN` 当成程序错误。

---

## 10. 面试问题与思考题

### 面试 Q1：如何向没有 PL 背景的同事一句话讲清 SMT 求解器和 Lean 4 的区别与配合方式？
- **参考答案**：SMT 求解器像“全自动数学方程求解机”，把程序约束扔进去自动找反例（`SAT`）或证无反例（`UNSAT`），适合局部自动推理但在复杂循环和大规模并发下容易超时；Lean 4 像“极其严格的数学裁判（类型检查内核）”，它可以由人类、SMT 或 LLM 用任意办法拼出证明步骤，但最后必须过内核逐条逻辑校验。两者结合就是“SMT/LLM 负责苦干搜证明，Lean 4 负责最终把关”。

### 思考题 1：为 RMSNorm 标量循环改写一个 `int32` 溢出反例
如果在第 5 节的证明中，我们把“数学理想整数”替换成真实的 32 位有符号补码位向量（Bit-Vector `int32`），请问 PO2（保持性）在 `D = INT_MAX` 时为什么会失败？SMT 求解器会返回什么？
- **参考分析**：当 `i = 2^31 - 1` 且循环条件允许 `i <= D` 或计算 `row * D` 时，`i + 1` 或 `row * D` 发生有符号 32 位回绕变为负数（$-2^{31}$），直接破坏 $0 \le i \le D$ 的不变量！SMT 求解器在 Bit-Vector 理论下会秒级返回 **`SAT`**，并给出具体反例 `row = 1048576, D = 4096`——这就是形式化位向量建模相比纯理想实数建模的威力。

---

## 11. 原始参考文献

### 核心必读（精选 2 篇）
1. **Alive2**: Nuno P. Lopes et al., *Alive2: Bounded Translation Validation for LLVM*, ACM PLDI 2021. `[C8]`
2. **Lean 4 Documentation**: *Theorem Proving in Lean 4*, [lean-lang.org](https://lean-lang.org/).

### 扩展阅读
3. **Hoare Logic 经典**: C. A. R. Hoare, *An Axiomatic Basis for Computer Programming*, Communications of the ACM, 1969.
4. **Z3 SMT Solver**: Leonardo de Moura & Nikolaj Bjørner, *Z3: An Efficient SMT Solver*, TACAS 2008.
