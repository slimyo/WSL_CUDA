# CUDA Graph：Graph 更新与参数修改（思路）

## 0. 问题与定义

`graph` 更新与参数修改解决的是“`graphExec` 已固化后，运行期某些 `kernel` 参数或指针需要变化，但不想每次都从头执行昂贵的 `instantiate`”的问题，它提供了从“原地覆写静态显存（零更新）”到“局部 `node` 参数修改 / 整份 `graph` 增量更新（`graphExecUpdate`）”再到“重新 `instantiate`”的分级更新思路。

$$\text{更新代价排序：}\quad \text{原地写静态显存（最低）} \ll \text{单 node 参数更新} < \text{graphExecUpdate} \ll \text{重新 capture + instantiate（最高）}$$

- 收益来源：当拓扑不变、仅少量 `node` 参数或指针改变时，复用已有 `graphExec` 的底层资源与拓扑结构，避免全量重建开销。
- 核心代价：增量更新受严格的拓扑一致性约束（不能随意增删 `node` 或改变依赖 `edge`），一旦不兼容仍需回退重建。
- **最容易误解的一点：如果变化的只是张量里的数值，而不是指针地址、shape 或拓扑，根本不需要调用任何 graph update API，直接往静态 buffer 里原地写值即可。**

## 1. 心智模型

沿用**“录制与回放”**比喻，区分三种修改方式：

| 比喻元素 | 对应技术对象 |
|---|---|
| 换抽屉里的原料（不碰磁带） | 原位覆写静态 buffer 里的显存数值 |
| 在碟片指定曲目上贴一小块参数补丁 | 单 `node` 参数更新（如改某 `kernel` 参数/指针） |
| 拿新母带对比旧碟片做增量热修 | 整份 `graph` 增量更新（`graphExecUpdate`） |
| 彻底重压一张新碟片 | 重新 `instantiate` 生成新 `graphExec` |

拆成 3 个动作：
- **原位改数据（CPU 发起拷贝 → GPU 覆写）**：如果只有张量内容变了，指针、shape、拓扑全不变，就直接原地写入静态 buffer 后 `replay`；否则进入参数/拓扑更新判定。
- **增量打补丁（`node` 参数更新或 `graphExecUpdate`，CPU 驱动执行）**：如果拓扑结构和 `node` 类型完全不变、仅参数（如指针或标量）变化，就原地更新 `graphExec` 并直接复用；否则更新返回失败。
- **回退重压（重新 `instantiate`，CPU 驱动较重操作）**：如果拓扑变了（增删 `node`、改 `edge`）或增量更新返回不兼容，就重新 `instantiate` 新 `graphExec`（或直接切换到预先录好的其他 `bucket`）。

> 改值不动带，改参贴补丁；拓扑一旦变，重压或换带。

## 2. 机制与原理

### 开销从哪来

一次完整的 `instantiate` 需要驱动遍历整个 DAG、校验所有 `node` 与 `edge`、分配内部执行结构与资源，耗时往往在数 $\text{ms}$ 到十余 $\text{ms}$ 量级（估算，非实测）。如果业务每几步就需要切换权重指针（例如多租户 LoRA 切换）或修改某个 `kernel` 的标量参数，每次都销毁重建 `graphExec` 会把 `graph` 省下的 `launch` 收益彻底吃光。

### 为什么有效（省了什么，没省什么）

区分两类信息是理解 `graph` 更新的关键：
1. **间接数据（存在显存里的值）**：`graphExec` 里只存了指向该显存的指针。只要指针不动，显存里的值怎么改，`graphExec` 都无需任何更新。因此工程上最高效的优化，是把原本按值传入 `kernel` 的动态标量（如 `step_id`、`seq_len`）改造为“放进 GPU 静态 buffer、通过固定指针间接读取”。
2. **直接烘焙进 `node` 的参数与拓扑**：如 `kernel` 指针参数、grid/block 维度、`node` 数量与 `edge` 依赖。
   - **单 `node` 参数更新**：直接定位 `graphExec` 里的某个 `node`，原地替换其参数包，无需重新 `capture` 整张 `graph`。
   - **整份 `graph` 增量更新（`graphExecUpdate`）**：先录出一份新 `graph` 模板，驱动将其与旧 `graphExec` 逐节点比对；若拓扑一致，就只刷新变化的参数，省去重新分配内部执行结构与全量校验的开销。
   - **条件节点（`conditional node`）**：新版 CUDA 提供了在 GPU 侧根据条件值决定是否执行子 `graph` 或循环的机制（具体支持的版本与节点类型细节待核实），把简单动态分支留在 GPU 内部处理，避免回 CPU 修改 `graph`。

- **省了什么**：原地写值省去了全部更新开销；增量更新省去了重新 `instantiate` 时的结构重建与资源重分配开销。
- **没省什么**：增量更新无法突破拓扑变化限制；若采用 `graphExecUpdate`，构造新 `graph` 模板本身的 `capture` 成本依然存在。

### 约束从哪来

源于 §2 的“固定操作序列 + 固定参数”：`graphExec` 的内存布局和驱动调度表是按录制时的 DAG 拓扑预先拍平的。修改单个 `node` 的数值或指针不会破坏拍平后的结构，因此可以热更新；一旦增删 `node`、`node` 类型改变或 `edge` 依赖改变，原有拍平结构就无法原地容纳，驱动只能拒绝增量更新并要求重新 `instantiate`。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：更新路径分级路由

```text
function execute_with_possible_update(graph_exec, change_type, new_data, target_node, new_params, run_stream):
    // 路径 1：仅张量内容变化（最常见、开销最低）
    // 要求：指针地址、shape、DAG 拓扑完全不变
    if change_type == "VALUE_ONLY":
        copy_in_place(dst=static_in, src=new_data, stream=run_stream)
        graph_launch(graph_exec, stream=run_stream)
        return graph_exec

    // 路径 2A：仅单个已知 node 的参数/指针变化
    // 要求：target_node 属于 graph_exec，且仅改参数不改拓扑与 node 类型
    if change_type == "SINGLE_NODE_PARAM":
        set_node_params(graph_exec, target_node, new_params)
        graph_launch(graph_exec, stream=run_stream)
        return graph_exec

    // 路径 2B / 3：多处参数变化，尝试整份 graph 增量更新；失败则回退重建
    // 要求：先录制出新模板 new_graph
    new_graph → capture_new_template()
    status → graph_exec_update(graph_exec, new_graph)
    if status == "SUCCESS":
        destroy(new_graph)
        graph_launch(graph_exec, stream=run_stream)
        return graph_exec
    else:
        // 拓扑不兼容，回退到重新 instantiate
        destroy(graph_exec)
        graph_exec → instantiate(new_graph)
        destroy(new_graph)
        graph_launch(graph_exec, stream=run_stream)
        return graph_exec
```

### 第 2 步：标量间接化改造（把路径 2 降级为路径 1）

```text
// 改造前：step_id 作为 CPU 标量烘焙进 kernel 参数，每步变化都会触发参数更新
// kernel_before(x_ptr, step_id_scalar)

// 改造后：step_id 放在 GPU 静态地址中，kernel 只接收固定指针
function step_with_indirection(graph_exec, static_step_buf, current_step, run_stream):
    // 要求：static_step_buf 地址固定，与 capture 时一致
    copy_in_place(dst=static_step_buf, src=current_step, stream=run_stream)
    graph_launch(graph_exec, stream=run_stream) // 零 graph update 开销
```

| 场景 | 做法 |
|---|---|
| 输入 token、KV `seq_lens`、attention mask 数值变化 | 走路径 1：原地覆写静态 buffer，不做 graph update |
| 单个 `kernel` 的权重指针切换（如固定结构切 LoRA） | 走路径 2A：单 `node` 参数更新，或改用指针表间接寻址 |
| 多处参数同时变动但拓扑不变 | 走路径 2B：尝试 `graphExecUpdate`，失败再回退重建 |
| 模型增删层、`node` 数量或 `edge` 改变 | 走路径 3：重新 `instantiate`，或提前为不同拓扑预录多份 `graphExec` |
| GPU 内部简单 `if` / `while` 退出条件 | 可评估 `conditional node`（版本支持与框架集成度待核实）或拆出 `graph` |

## 4. 推演例子

### 例 1（三种更新路径选型推演）

假设：一个已录制好的 LLM `decode` `graphExec`，运行期先后遇到 4 种变化，按第 1 步路由规则逐一判定：

- 变化 1（新一轮 `input_ids` 数值到达）：指针与 shape 不变 → 命中路径 1 → 原位拷入 `static_in`，零更新成本。
- 变化 2（所有请求的 `seq_lens` 数组加 1）：`seq_lens` 放在预分配的 GPU 静态 metadata buffer 中 → 指针与 shape 不变 → 命中路径 1 → 原位覆写 metadata buffer，零更新成本。
- 变化 3（保持模型层数与 shape 不变，把某线性层的 LoRA 权重指针从租户 A 切到租户 B）：拓扑不变、单 `node` 指针参数变 → 命中路径 2A → 更新该 `node` 参数（或预先把指针表放进 GPU 间接寻址以退化回路径 1）。
- 变化 4（某请求临时开启一个额外的输出后处理 `kernel`）：`node` 数量增加、拓扑变化 → `graphExecUpdate` 返回拓扑不兼容 → 命中路径 3 → 必须重新 `instantiate` 或提前准备带/不带后处理的两份 `graphExec`。

**结论**：推理场景中绝大多数“看起来像动态参数”的变化，本质上都可以通过静态 buffer 留在路径 1，真正需要调用 update API 的场景远少于直觉。

### 例 2（更新开销 vs 重建开销摊销推演）

假设（估算，非实测）：单步 `eager` 耗时 $3.20\,\text{ms}$，单步 `replay` 耗时 $1.94\,\text{ms}$（每步净省 $1.26\,\text{ms}$）；重新 `capture` 耗时 $5.0\,\text{ms}$，重新 `instantiate` 耗时 $15.0\,\text{ms}$；`graphExecUpdate` 耗时 $0.8\,\text{ms}$；单 `node` 参数更新耗时 $0.05\,\text{ms}$。

- 场景 A（每 1 步都要改 1 个指针参数）：
  - 全量重建（`capture + instantiate + replay`）：$5.0 + 15.0 + 1.94 = 21.94\,\text{ms} \gg 3.20\,\text{ms}$（严重变慢）。
  - 重新 `capture` + `graphExecUpdate` + `replay`：$5.0 + 0.8 + 1.94 = 7.74\,\text{ms} > 3.20\,\text{ms}$（每步都做同样不划算）。
  - 单 `node` 参数更新 + `replay`：$0.05 + 1.94 = 1.99\,\text{ms} < 3.20\,\text{ms}$（每步仍净省 $1.21\,\text{ms}$）。
- 场景 B（每 $M = 10$ 步才更新一次参数，采用 `capture + graphExecUpdate` 共 $5.8\,\text{ms}$）：
  - 10 步总耗时：$5.8 + 10 \times 1.94 = 25.2\,\text{ms}$，均摊 $2.52\,\text{ms/step} < 3.20\,\text{ms}$，划算。

**结论**：只有单 `node` 轻量更新能承受“每步一改”；凡涉及重新 `capture` 再 `graphExecUpdate` 的路径，都需要跨多步摊销才能跑赢 `eager`（估算，非实测）。

反向自查：计算场景 B（每次更新成本 $5.8\,\text{ms}$）的最小摊销步数 $M_{min}$。$M_{min} = \lceil 5.8 / 1.26 \rceil = \lceil 4.60 \rceil = 5$ 步。代入检验：$M = 4$ 时为 $5.8 + 4 \times 1.94 = 13.56\,\text{ms} > 4 \times 3.20 = 12.80\,\text{ms}$（亏）；$M = 5$ 时为 $5.8 + 5 \times 1.94 = 15.50\,\text{ms} < 5 \times 3.20 = 16.00\,\text{ms}$（赚）。临界点 $M = 5$ 成立，故 $M = 10$ 必然划算 ✓。

### 例 3（标量间接化改造推演）

假设：位置编码（RoPE）`kernel` 原本接收 CPU 标量 `int pos_offset`，每个 `decode` step `pos_offset` 递增 1。

- 改造前：`pos_offset` 被按值写死在 `graphExec` 的 `kernel` 参数包里 → 若不更新 `node` 参数，每次 `replay` 都会用同一个旧位置做旋转编码（静默算错）；若每步更新，框架需要定位底层 `node` 句柄，工程复杂。
- 改造后（应用第 2 步）：把 `pos_offset` 改为固定地址的 GPU 1 元素静态数组 `pos_buf`，`kernel` 签名改为读取 `pos_buf[0]` → 每步只需在 `replay` 前原地写入新值（甚至在 `graph` 末尾加一个小 `kernel` 让 `pos_buf[0] += 1`）→ 完全消除 `graph update`。

**结论**：把动态标量改造成“固定指针 + GPU 侧静态 buffer 读取”，是深度学习推理框架绕开 `graph update` 复杂度的最常用设计。

## 5. 约束与边界条件

以下约束均源于 §2 的“拍平后的固定 DAG 结构”：

- **静态地址**：路径 1 严格要求 `static_in` / `static_step_buf` 地址不变；路径 2A 若更新设备指针，新指针必须指向合法且在 `replay` 期间不被释放的显存。
- **静态 shape**：修改 `kernel` 的 grid/block 维度虽在部分参数更新场景可行，但不能超出预分配静态 buffer 与 `memory pool` 的容量边界，否则触发越界访问。
- **禁止的操作**：
  - 试图通过 `graphExecUpdate` 增删 `node`、改变 `node` 类型或改变 `edge` 依赖 → 返回更新失败（显性报错，需回退重建）。
  - 在 `graphExec` 正在 GPU 上执行且未同步保护时并发修改其内部参数 → 行为未定义或数据竞争（具体并发安全规则依 CUDA 版本而异，待核实）。
- **退化情况**：更新频率过高（如每步都触发整份 `graph` 的 `capture + graphExecUpdate`）时，更新耗时高于省下的 `launch` 耗时，退化为比 `eager` 更慢。
- **显存代价**：`graphExecUpdate` 期间需要短暂同时持有旧 `graphExec` 与新 `graph` 模板；若改为“预录多份不同配置的 `graphExec`”，则会增加 `graph` 实例数量与启动耗时。

## 6. 工程技巧

1. **优先做“数据间接化”，把 `graph update` 当作备选方案**：在 PyTorch 等高层框架中，直接拿到并修改底层 `graphExec` 里某个 `node` 的句柄往往不如“把动态标量放进静态 GPU tensor”来得简洁稳定。
2. **用 `graphExecUpdate` 时必须写好 fallback 分支**：驱动可能因为细微的拓扑或属性差异拒绝增量更新，工程代码永远要把“更新失败 → 销毁并重新 `instantiate`”作为标准兜底路径。
3. **关注 `conditional node` 的适用范围**：当循环次数或跳过某子模块的判断可以在 GPU 侧用一个标志位决定时，`conditional node` 能把控制流下沉到 GPU 侧，但其在高层深度学习框架中的原生支持程度仍需按实际版本核实（待核实）。

## 7. 在推理框架中的应用

- **metadata 全部走静态 GPU buffer 间接读取（如 `positions`、`slot_mapping`、`seq_lens`、`block_tables`）** → 把每步都在变的推理元数据全部归入路径 1（原地覆写，零 `graph update`） → 代价是算子实现必须支持从 GPU buffer 读取元数据，而不能依赖 CPU 标量传参。
- **多拓扑差异通过预录多份 `graphExec` 或 `piecewise` 拆分解决，而非运行期频繁 `graphExecUpdate`** → 避免运行期 `capture`/重建带来的延迟毛刺 → 代价是增加启动期录制数量或拆分点开销。

## 8. 面试要点

### Q1：CUDA Graph 录好之后，里面的参数还能改吗？有哪些方式？
- 仅张量数值变化：不需要任何 `graph update`，直接原地写入静态 buffer 后 `replay`。
- 拓扑不变、少量 `node` 参数/指针变化：可用单 `node` 参数更新或 `graphExecUpdate` 原地热更新 `graphExec`。
- 拓扑或 `node` 类型变化：增量更新失败，必须重新 `instantiate` 或切换到其他预录 `graphExec`。

### Q2：为什么推理框架很少在每一步调用 `graphExecUpdate`，而是倾向于静态 metadata buffer？
- `graphExecUpdate` 需要先录出新 `graph` 模板再比对，耗时仍在毫秒量级（估算），高频调用会吃掉收益。
- 把动态标量/索引（如 `seq_lens`、位置索引）放进固定地址的 GPU 静态 buffer，由 `kernel` 间接读取，每步只需原地 `copy_`，开销极低且逻辑简单。

### Q3：`graphExecUpdate` 什么时候会失败？失败了怎么处理？
- 当新 `graph` 与旧 `graphExec` 的拓扑不一致（`node` 增删、`edge` 变化、`node` 类型改变或某些不支持原地更新的属性变化）时会失败。
- 标准处理：释放旧 `graphExec`，对新 `graph` 重新调用 `instantiate` 生成新实例。

### Q4：如果模型里有 `if` 分支或循环（如投机解码或动态退出），`graph` 怎么处理？
- 方案 1：把分支点拆到 `graph` 外部（`piecewise graph`），分支前后的静态段各自进子 `graph`。
- 方案 2：把小分支改写成无分支的固定计算（mask 屏蔽无效部分）。
- 方案 3：在支持的新版 CUDA 中考虑 `conditional node` 将简单条件判断下沉到 GPU 侧（具体框架支持度待核实）。

### Q5：单 `node` 参数更新与 `graphExecUpdate` 的核心区别是什么？
- 单 `node` 参数更新直接修改 `graphExec` 中指定 `node` 的参数包，无需重新 `capture` 整张 `graph`，开销极低，但需要持有具体 `node` 句柄（在高层框架中较难直接暴露）。
- `graphExecUpdate` 面向整张新 `graph` 模板做自动 diff 更新，接口更通用，但需要承担构造新模板的开销。

### 追问方向
- **追问 1**：如果在 `graph` 末尾加一个很小的 `kernel` 让 `step_id` 在 GPU 侧自增，有什么好处？→ 回答思路：连 CPU 到 GPU 的标量原地拷贝都省掉了，多个连续 `decode` step 之间进一步减少 host-device 交互。
- **追问 2**：LoRA 多租户推理时，不同请求用不同 LoRA 权重，怎么兼容 CUDA Graph？→ 回答思路：常见做法不是每步 `graph update`，而是把各租户 LoRA 权重指针汇总成一张静态 GPU 指针表 + 请求索引数组，由 grouped/batched LoRA `kernel` 间接索引读取（具体实现视框架而定，待核实）。
- **追问 3**：`graph` 里的 `kernel` 可以动态修改 grid 维度吗？→ 回答思路：底层单 `node` 参数更新可修改 launch 配置，但不得突破静态 buffer 与 `memory pool` 的分配上限，实际推理中仍以多 `bucket` 预录为主。
