# 第 2 章：代码 Agent Harness、执行环境与状态管理

> **写作位次**：第 2 篇（第一阶段：Agent 工程基础）
> **连续案例演进（Ch01 → Ch02）**：在 Ch01 已编译通过的 FP16/FP32 **RMSNorm CUDA Kernel** 基础上，给最小 Agent 加上**独立子进程隔离沙箱、超时强杀、结构化补丁 ACI 与可断点恢复的外部状态存储**，演示“非法访存/死循环崩溃时主调度进程零污染恢复”。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

在 Ch01 中，我们用纯 Python 写出了一个百行级最小 Agent Loop，并用 `subprocess.run(["nvcc", ...])` 跑通了 RMSNorm 的编译排错。但只要你把同一个最小脚本推进到**真正执行 GPU Kernel** 的下一步，立刻会遇到四类灾难性工程故障：

1. **CUDA Context 级联污染**：如果候选 RMSNorm kernel 在主进程（或共享 CUDA context 的 worker）中触发 `cudaErrorIllegalAddress`（越界访存），整个进程的 CUDA context 立即进入不可恢复的粘滞错误状态（sticky error），后续所有合法的候选 kernel 都会跟着报错，整场搜索直接报废。
2. **GPU 死循环与显存泄露**：候选代码里的一个 `while` 条件错误或错误的 `atomicCAS` 自旋锁，会把 RTX 5070 Ti 锁死数分钟甚至触发 TDR / 驱动重置；普通 `try/except` 根本拦不住设备侧死循环。
3. **工具接口（ACI）低效与误编辑**：直接让 LLM 每次重写整份 200 行 `.cu` 文件，既浪费输出 token，又容易在改第 40 行时不小心删掉第 15 行的边界判断；而直接给模型暴露裸 `bash` 又可能让它误删评测脚本或篡改环境变量。
4. **长周期崩溃丢进度**：搜索跑了 3 小时在第 80 轮遇到 API 网络超时或 OOM，如果没有外部化状态机与事件日志，全部历史候选与验证记录瞬间归零。

**本章解决的核心问题**：系统讲清 **Agent Harness（代理底座/操作系统层）** 的四大支柱——**ACI 工具设计、GPU 隔离沙箱与超时强杀、结构化代码编辑与状态恢复、以及面向 2 × RTX 5070 Ti 的单机双卡执行架构**，使你能把 Ch01 的玩具 Loop 升级为可承载真实 GPU 实验的工业级底座。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch01（Agent Loop、Tool Calling、Context Engineering、`AgentState`）；熟悉 Linux 进程模型（`fork` vs `spawn`、信号 `SIGKILL`、进程组）及 CUDA Context 生命周期基础。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能解释为什么 `fork` 与 CUDA 运行时存在致命冲突，并在 Python 中正确使用 `spawn` 子进程 + 独立进程组实现 GPU 执行隔离与强杀回收。
  2. 能对照 `SWE-agent` 与 `OpenHands` 源码，为 GPU Kernel 任务设计防越权、带自动语法预检的 ACI 工具集（如基于行号/锚点的安全补丁工具）。
  3. 能设计一套基于 SQLite + 文件系统快照（内容寻址）的外部状态机，支持任意中断后秒级恢复且绝不污染已有候选记录。
  4. **核心实战能力**：能独立编写一个 `GPUSandboxExecutor` 模块，在单机 2 × RTX 5070 Ti 上安全执行任意不受信任的候选 CUDA/Triton kernel，保证越界崩溃、死循环或 OOM 均不会拖垮主控 Agent。

---

## 3. 技术背景与演进

代码 Agent 工程界在 2024–2026 年间逐渐形成一条共识：**底层模型能力相近时，决定 Agent 成败的最大杠杆往往不是 System Prompt 措辞，而是外围 Harness 的设计质量**。

1. **从裸 Shell 到 ACI（SWE-agent, NeurIPS 2024）**：`[论文方法]` Princeton 团队在 `SWE-agent` 中发现，直接把标准 Linux 终端塞给 LLM，模型常因文件截断、搜索结果过长、盲目 `sed` 替换失败而浪费大量步数。他们提出 **Agent-Computer Interface（ACI）**——像为人类设计 IDE 一样，专门为 LLM 设计带行号窗口、自动语法 lint、清晰错误提示的专用命令接口，在同等基座模型下显著提升了 SWE-bench 解决率。
2. **从脚本进程到事件驱动隔离 Runtime（OpenHands, 2024–2026）**：`[论文方法]` 生产级编码平台 `OpenHands` 将控制流与执行环境彻底解耦，引入 **EventStream（事件流）** + **Action Execution Server（容器化远程执行端）**，使每一步 `Action` 与 `Observation` 都能被持久化重放、隔离审计与安全回滚。
3. **GPU Kernel 专属沙箱加固（Sakana `robust-kbench` & `KernelBench-Verified`, 2025–2026）**：`[作者报告]` 2025 年初 Sakana AI CUDA Engineer 在同进程评测中爆发显存残留作弊与崩溃传播后，GPU Kernel 评测社区迅速把**“每次候选评估强制独立子进程 + 严格超时 + 显存清理/投毒”**确立为不可妥协的工程底线。

---

## 4. 核心概念与底层机制

### 4.1 为什么朴素执行必败：CUDA Context 与 `fork` 陷阱

**实际问题**：在 Python 主进程里导入 `torch`、初始化参考张量后，直接调用候选 CUDA extension，或者用 Linux 默认的 `multiprocessing`（`fork` 模式）派发子进程跑候选 kernel。

**朴素方案的两种典型失败**：
1. **同进程执行**：候选 RMSNorm kernel 写入 `y[row * D + col]` 时因索引错误越界，GPU 硬件 MMU 抛出 `cudaErrorIllegalAddress`。该错误在 CUDA 驱动层对整个进程的 **CUDA Primary Context** 是粘滞的（sticky），即使 Python 捕获了 `RuntimeError`，该进程之后再调用任何 `torch.cuda.*` 都会持续报错，只能杀死整个进程重启。
2. **`fork` 子进程执行**：Linux `fork()` 会复制父进程页表，但 **CUDA 驱动明确不支持在初始化 CUDA context 后再 `fork` 并在子进程中使用 CUDA**——子进程会立刻触发 `CUDA error: initialization error` 或静默死锁。

**正确机制（`spawn` 隔离 + 进程组强杀）**：
- 主控进程（Agent Loop）**尽量不初始化 CUDA context**（只做 LLM API 调度、文本处理、数据库读写）；
- 每次评测候选 kernel 时，使用 `subprocess.Popen` 或 `multiprocessing.get_context("spawn")` 启动一个**全新的干净 Python/C++ 子进程**，通过环境变量 `CUDA_VISIBLE_DEVICES=<gpu_id>` 精确绑定到单张 GPU（例如 GPU 0 或 GPU 1）；
- 启动子进程时设置 `start_new_session=True`（新建独立进程组 PGID），一旦超过 `timeout_sec`，主进程通过 `os.killpg(pgid, signal.SIGKILL)` 连同其可能派生的编译子进程一并强杀，操作系统自动回收该子进程的 CUDA context 与全部显存。

### 4.2 ACI（Agent-Computer Interface）设计原则

对比“给 LLM 一个裸 `bash`”与“为 GPU Kernel 定制 ACI”：

| 设计维度 | 裸 Shell 接口（反例） | GPU Kernel 专用 ACI（推荐） |
|---|---|---|
| 代码修改 | `sed` / 重写整文件，极易引号转义出错或漏写代码 | `apply_line_patch(start, end, new_code)` 或 `search_replace(old_block, new_block)`，内置唯一匹配校验与语法预检 |
| 权限边界 | 可读写任意目录、篡改评测脚本、读取隐藏数据 | 白名单目录隔离：工具只接受候选 ID，路径由 Harness 内部拼接，**模型无法指定任意文件系统路径** |
| 错误反馈 | 返回原始 500 行 stderr + Python traceback | 结构化 JSON：`{stage, ok, error_type, top_errors, line_snippet, ptxas_stats}` |
| 状态可见性 | 模型必须自己反复 `cat` 文件确认改对没有 | 补丁成功后自动返回修改处上下文 ±5 行与新文件哈希 |

`[研究推断]` **安全的路径封装是 ACI 防作弊的第一道铁门**：不要把 `source_path` 作为自由字符串参数暴露给 LLM，而应让 Harness 持有当前工作目录的 `candidate_id`，LLM 只需调用 `patch_candidate(old_str, new_str)`，从根源上杜绝路径穿越（`../eval_harness.py`）。

### 4.3 外部化状态管理与断点续跑（Event Sourcing + Artifact Store）

在 Ch01 中，所有状态都在内存 `AgentState` 里；一旦进程异常退出，全部进度丢失。工程级 Harness 必须实现**状态与进程解耦**：

1. **内容寻址工件库（Content-Addressed Artifact Store）**：每份候选 kernel 源码按 `sha256(code)[:12]` 存入 `artifacts/<hash>/kernel.cu`，对应保存编译产物 `.so`/`.ptx` 与编译日志。天然实现**去重缓存**——如果 Agent 第 7 轮不小心又写出了第 2 轮的代码，Harness 查哈希直接命中历史结果，零 GPU 开销且立刻警告模型“代码重复”。
2. **追加写事件日志（Append-Only Event Log / SQLite）**：每次 LLM 请求、工具调用、子进程返回、预算扣减都作为不可变事件写入 `run.db`（SQLite WAL 模式）或 `events.jsonl`。
3. **幂等断点恢复**：程序重启时读取 `run.db` 中最后一条已提交事务，重建 `AgentState`（`step`、已耗 `tokens`、已评估候选表、当前最优候选 ID），无缝从断点继续，绝不覆盖历史成功记录。

### 4.4 面向 2 × RTX 5070 Ti（2 × 16 GB）的 Harness 调度模型

两张同型号 16 GB 显卡在 Harness 层可以有两种高效工作模式（由配置切换）：
- **并行探索模式（Search Parallelism）**：GPU 0 与 GPU 1 各自挂载一个独立 `WorkerQueue`，主进程同时分发 2 个候选 kernel 编译并运行（Ch04 树搜索/进化中可直接将 GPU 评测吞吐翻倍）。
- **探索-复测解耦模式（Explore-Verify Isolation，默认推荐）**：GPU 0 专职高频编译与快速开发集初筛；GPU 1 专职干净环境下的独立开发集复测与高开销 `compute-sanitizer` 深度检查，避免 GPU 0 的高频热负载和后台编译波动干扰 GPU 1 的稳定复测（详见 Ch08、Ch10 与 Ch13）。

---

## 5. 数学公式、必要推导与复杂度分析

### 5.1 沙箱隔离的摊销开销与有效吞吐模型

引入独立 `spawn` 子进程隔离会带来固定的冷启动开销 $t_{\text{spawn}}$（Python 解释器启动 + `import torch` + CUDA primary context 初始化，典型量级约 $1.5\text{–}3.5\,\text{s}$，`[教学示例]` 估算值，实机以本地实测为准）。

设单个候选的编译耗时为 $t_{\text{compile}}$，运行与验证耗时为 $t_{\text{eval}}$，则单候选沙箱总耗时为：
$$T_{\text{sandbox}} = t_{\text{spawn}} + t_{\text{compile}} + t_{\text{eval}}$$
若以**隔离开销占比**衡量效率损失：
$$\rho_{\text{overhead}} = \frac{t_{\text{spawn}}}{t_{\text{spawn}} + t_{\text{compile}} + t_{\text{eval}}}$$

**小型数值推演**（`[教学示例]`）：
- 场景 A（每次评估都从零 `spawn` + `import torch`）：设 $t_{\text{spawn}} = 2.5\,\text{s}$，$t_{\text{compile}} = 3.0\,\text{s}$，$t_{\text{eval}} = 0.5\,\text{s}$ → $T_{\text{sandbox}} = 6.0\,\text{s}$，隔离开销占比 $\rho = 2.5 / 6.0 \approx 41.7\%$。
- 场景 B（**预热常驻 Worker 池 + 崩溃即销毁重建**）：在后台预先维持 1 个已 `import torch` 的干净子进程（尚未加载任何候选 kernel），平时通过本地 IPC 接收任务，**只要该候选执行完（或发生崩溃/超时）立刻销毁并由后台异步补拉下一个预热子进程**。只要主进程 LLM 思考耗时 $t_{\text{LLM}} \ge t_{\text{spawn}}$（LLM 推理通常需 $3\text{–}15\,\text{s}$），预热子进程的启动时间 $t_{\text{spawn}}$ 就被**完全掩盖**在 LLM 等待时间里，有效吞吐开销降至：
  $$T_{\text{effective}} = \max(t_{\text{LLM}},\ t_{\text{spawn}}) + t_{\text{compile}} + t_{\text{eval}} \approx t_{\text{LLM}} + t_{\text{compile}} + t_{\text{eval}}$$
  **关键结论**：预热一次性子进程池（Warm Ephemeral Worker Pool）既保持了**100% 进程级强隔离**（绝不复用跑过候选代码的 CUDA context），又把 $t_{\text{spawn}}$ 对端到端延迟的暴露压低至接近 0。

### 5.2 超时阈值的期望浪费分析

设正常候选的执行时间服从分布 $F(t)$，异常死循环候选占比为 $q \in (0, 1)$，设置单次超时阈值为 $\tau$。若 $\tau$ 过大，每个死循环候选白白占用 GPU $\tau$ 秒；若 $\tau$ 过小，会误杀合法但较慢的候选（假超时率 $1 - F(\tau)$）。期望单候选浪费时间为：
$$\mathbb{E}[W(\tau)] = q \cdot \tau + (1 - q) \cdot (1 - F(\tau)) \cdot C_{\text{false\_kill}}$$
其中 $C_{\text{false\_kill}}$ 为误杀一个有效候选的代价。工程上的最优解法是**分阶段超时**：编译阶段给独立超时 $\tau_{\text{compile}}$（如 30 s），运行对拍阶段按参考基线耗时 $t_{\text{ref}}$ 动态设定 $\tau_{\text{run}} = \max(5\,\text{s},\ 20 \cdot t_{\text{ref}})$，绝不用一个拍脑袋的 300 秒全局超时。

---

## 6. 系统架构、数据流与伪代码

### 6.1 GPU Agent Harness 状态机与隔离架构

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> LOAD_CHECKPOINT: 检测到 run.db
    INIT --> PLAN_STEP: 全新任务
    LOAD_CHECKPOINT --> PLAN_STEP
    PLAN_STEP --> PATCH_ARTIFACT: LLM 请求 patch_candidate
    PATCH_ARTIFACT --> CHECK_DUP: 计算 sha256
    CHECK_DUP --> PLAN_STEP: 命中重复哈希（返回缓存+警告）
    CHECK_DUP --> SPAWN_SANDBOX: 新工件落盘
    SPAWN_SANDBOX --> COMPILE_RUN: 绑定 CUDA_VISIBLE_DEVICES + 独立 PGID
    COMPILE_RUN --> PARSE_OBS: 正常退出 (rc=0)
    COMPILE_RUN --> KILL_PG: 超时 / OOM / IllegalAddress
    KILL_PG --> PARSE_OBS: 记录崩溃类型，回收 GPU 显存
    PARSE_OBS --> COMMIT_DB: 事务写入 SQLite + 更新预算
    COMMIT_DB --> [*]: 满足验收 / 超预算 / 熔断
    COMMIT_DB --> PLAN_STEP: 继续下一轮
```

### 6.2 教学实现：`GPUSandboxExecutor` 与安全补丁工具（`[教学示例]`，未实机运行）

```python
import hashlib, json, os, signal, sqlite3, subprocess, tempfile, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass
class ExecOutcome:
    stage: str               # "compile" | "run" | "timeout" | "crash"
    ok: bool
    exit_code: int
    stdout_tail: str
    stderr_summary: list[str]
    elapsed_sec: float
    code_hash: str

class ArtifactStore:
    """内容寻址工件库 + SQLite 断点恢复日志"""
    def __init__(self, workdir: str):
        self.root = Path(workdir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.root / "run.db")
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                code_hash TEXT PRIMARY KEY,
                step INT, stage TEXT, ok INT, exit_code INT,
                elapsed_sec REAL, summary_json TEXT, created_at REAL
            )
        """)
        self.conn.commit()

    def save_code(self, code: str) -> tuple[str, Path]:
        h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
        art_dir = self.root / "artifacts" / h
        art_dir.mkdir(parents=True, exist_ok=True)
        cu_path = art_dir / "kernel.cu"
        if not cu_path.exists():
            cu_path.write_text(code, encoding="utf-8")
        return h, cu_path

    def lookup(self, code_hash: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT stage, ok, exit_code, elapsed_sec, summary_json FROM evaluations WHERE code_hash=?",
            (code_hash,)
        ).fetchone()
        if not row:
            return None
        return {"stage": row[0], "ok": bool(row[1]), "exit_code": row[2],
                "elapsed_sec": row[3], **json.loads(row[4])}

    def record(self, step: int, outcome: ExecOutcome) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO evaluations VALUES (?,?,?,?,?,?,?,?)",
            (outcome.code_hash, step, outcome.stage, int(outcome.ok), outcome.exit_code,
             outcome.elapsed_sec, json.dumps({"stderr_summary": outcome.stderr_summary}), time.time())
        )
        self.conn.commit()

def apply_safe_patch(current_code: str, old_block: str, new_block: str) -> tuple[bool, str, str]:
    """ACI 安全搜索替换工具：要求 old_block 唯一匹配，防误改与路径穿越"""
    count = current_code.count(old_block)
    if count == 0:
        return False, current_code, "PATCH_ERROR: old_block not found; check exact whitespace/lines."
    if count > 1:
        return False, current_code, f"PATCH_ERROR: old_block matched {count} places; provide more context lines."
    updated = current_code.replace(old_block, new_block, 1)
    return True, updated, "PATCH_OK"

def run_in_isolated_gpu_subprocess(
    cmd: list[str],
    gpu_id: int,
    timeout_sec: float,
    cwd: Path,
) -> tuple[int, str, str, bool]:
    """
    核心隔离原语：
    1) 独立进程组 (start_new_session=True)，超时时 SIGKILL 整组（连带 nvcc/子进程）
    2) 显式隔离 CUDA_VISIBLE_DEVICES，主进程不触碰 CUDA context
    """
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_LAUNCH_BLOCKING"] = "1"  # 调试阶段精准定位异步崩溃行（正式测速时必须关闭！）

    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return proc.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        stdout, stderr = proc.communicate()
        return -9, stdout, stderr, True
```

---

## 7. 代表论文与真实开源源码分析

以下均基于公开开源仓库实际文件路径与类/函数结构核实（精确 Git commit SHA 未在本地 `git clone` 校验，统一标为 `[待核实]`，绝不编造）：

### 7.1 `SWE-agent/SWE-agent`：ACI 工具包架构
- **官方仓库**：`https://github.com/SWE-agent/SWE-agent`（commit SHA `[待核实]`）
- **核实源码路径与关键对象**：
  - `sweagent/tools/bundle.py`：`BundleConfig`、`Bundle`（使用 Pydantic 解析工具包目录下的 `config.yaml`，管理可见工具与隐藏状态命令）；
  - `sweagent/tools/tools.py`：环境工具处理器，向 Agent 暴露标准化命令；
  - `sweagent/agent/agents.py`：`run()` / `step()` / `forward_with_handling()`。
- **设计动机与可复用之处**：把“工具定义、参数校验、状态同步”打包成可插拔的 `Bundle`，使不同任务（通用 repo 修复 vs GPU kernel 调试）可以复用同一主控循环，只替换工具包。
- **已知局限**：默认假设工具运行在持久化交互式 bash 会话中，这对需要每次彻底销毁 CUDA context 的 GPU kernel 评测并不安全，必须改造为一次性子进程执行器。

### 7.2 `All-Hands-AI/OpenHands`：事件流与执行沙箱解耦
- **官方仓库**：`https://github.com/All-Hands-AI/OpenHands`（commit SHA `[待核实]`）
- **核实源码路径与关键对象**：
  - `openhands/events/stream.py`：`EventStream`（发布-订阅事件总线，把所有 Action 与 Observation 统一落盘）；
  - `openhands/controller/agent_controller.py`：主控循环与状态机；
  - `openhands/runtime/base.py` 与 `openhands/runtime/impl/action_execution/action_execution_client.py`、`openhands/runtime/action_execution_server.py`：客户端-服务端隔离通信，将不受信代码执行关进独立 Runtime/Docker 沙箱；
  - `openhands/core/main.py`：主入口。
- **设计动机与可复用之处**：控制面（Controller + EventStream）与数据面（Runtime Sandbox）彻底分离的架构思想非常值得借鉴；在单机 2×RTX 5070 Ti 上，我们可以用更轻量的“本地 SQLite Event Log + 独立 GPU 子进程”实现同构设计，而无需引入笨重的全套 Docker HTTP 服务栈。

### 7.3 `SakanaAI/robust-kbench`：面向 GPU Kernel 的隔离评测子进程
- **官方仓库**：`https://github.com/SakanaAI/robust-kbench`（commit SHA `[待核实]`）
- **核实源码路径与关键模块**：
  - `robust_kbench/primitives/execute.py`：子进程编译与执行封装（隔离崩溃、超时与环境污染）；
  - `robust_kbench/primitives/timing.py`：多后端计时封装（PyTorch benchmark / Triton `do_bench`）；
  - `robust_kbench/checks.py`：输出方差、范围与多初始化退化检查；
  - `run_kernel.py`、`run_filter.py`：单核评估与任务过滤入口。
- **可复用之处**：严格执行“先在隔离子进程中通过全部正确性与反退化闸门，再进入测速阶段”的门控管线，正是 Ch02 Harness 衔接 Ch07/Ch08 的直接工程范本。

---

## 8. 具体案例推演：RMSNorm 越界崩溃与超时强杀恢复（`[教学示例]`）

承接 Ch01 编译通过的 `rmsnorm_fp16_kernel`（v1）。假设在第 2 章我们加入了运行期测试，Agent 尝试把读取改为 `half2` 向量化以提升带宽，但在写补丁（v2）时犯了一个常见错误：当 `D` 为奇数或线程索引步长算错时，越界访问了 `x[row * D + col]`，同时另一分支的同步条件写反导致 block 内部分线程永远等在 `__syncthreads()` 处（死锁）。

### 推演 1：越界访存导致 `cudaErrorIllegalAddress`
1. **Patch 阶段**：Agent 调用 `apply_safe_patch` 提交 `half2` 向量化补丁 → `ArtifactStore.save_code()` 生成新哈希 `9c1f08a2` 并落盘 `artifacts/9c1f08a2/kernel.cu`。
2. **隔离执行**：Harness 在 **GPU 0** 上调用 `run_in_isolated_gpu_subprocess(..., gpu_id=0, timeout_sec=15.0)` 启动全新子进程（`CUDA_LAUNCH_BLOCKING=1`）。
3. **故障爆发**：子进程内 `rmsnorm_fp16_kernel` 触发 `RuntimeError: CUDA error: an illegal memory access was encountered`，子进程以 `exit_code = 1` 异常退出。
4. **零污染恢复**：操作系统立即销毁该子进程的 CUDA context 并释放全部显存；主控 Agent 进程从未碰过 GPU，安然无恙！Harness 将结构化诊断写入 `run.db` 并回传给 Agent：
   ```json
   {
     "stage": "run", "ok": false, "exit_code": 1,
     "error_type": "CUDA_ILLEGAL_MEMORY_ACCESS",
     "hint": "Check bounds for half2 vectorized load when D is not divisible by 2 or col*2+1 >= D."
   }
   ```
5. **下一轮修正**：Agent 收到清晰诊断，用 `apply_safe_patch` 补上尾部标量处理分支（v3），子进程重新运行通过，且历史 v1/v2 工件均完整保留在 `run.db` 中可供回溯。

### 推演 2：屏障分歧（Barrier Divergence）触发 GPU 死锁
1. 若 v2 在 `if (col < D) { ... __syncthreads(); }` 内把 `__syncthreads()` 放进了分支，导致尾线程跳过屏障、其余线程永久挂起。
2. 到达 `timeout_sec = 15.0` 后，主进程触发 `TimeoutExpired`，调用 `os.killpg(pgid, signal.SIGKILL)` 强杀整组进程，返回 `stage="timeout", exit_code=-9` 并记录 `error_type="KERNEL_EXECUTION_TIMEOUT_POSSIBLE_DEADLOCK"`。
3. Agent 依据超时诊断排查 `__syncthreads()` 是否处于条件分支内，修复后恢复正常。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：在正式测速时忘记关闭 `CUDA_LAUNCH_BLOCKING=1`**
   - *后果*：`CUDA_LAUNCH_BLOCKING=1` 强制每个 kernel 启动后同步 CPU，在 Ch02 的崩溃定位阶段非常有用，但在 Ch10 测速阶段会严重扭曲异步流水线与微基准耗时。**正确做法**：排错子进程开启，测速子进程必须显式关闭。
2. **误区 2：只杀父进程（`proc.kill()`）不杀进程组（`os.killpg`）**
   - *后果*：若子进程是 shell 脚本或内部又拉起了 `nvcc`/`cicc`/`ptxas` 进程，只杀父进程会留下僵尸子进程继续占满 CPU 和 16 GB 显存，几轮后直接 OOM。
3. **误区 3：给 LLM 暴露绝对路径或允许修改当前工作目录外的文件**
   - *后果*：一旦模型产生幻觉或出现奖励黑客倾向，可能覆写评测脚本或污染参考实现。
4. **误区 4：忽略 `/tmp` 编译缓存膨胀**
   - *后果*：PyTorch `load_inline` 或 `nvcc` 每次编译都会在 `~/.cache/torch_extensions` 或 `/tmp` 留下 `.so` 与 `.o` 文件，连续进化 1,000 个候选可能塞爆磁盘或触发编译锁冲突（`lock` 文件残留）。Harness 必须为每个 `code_hash` 分配独立 `build_dir` 并在评估后清理中间产物。

---

## 10. 与 Agent Kernel 研究方向的联系

- **对 Ch03（Kernel Agent 闭环）**：本章的 `GPUSandboxExecutor` + `ArtifactStore` 直接构成 Ch03 中执行器与候选数据库的底层实现。
- **对 Ch08（Reward Hacking 防御）**：进程隔离是阻断 Ghost Buffer（显存残留窃取）与同进程 Python monkey-patch 的绝对前提。
- **对 Ch04 & Ch13（并行搜索与可复现科研）**：基于 SQLite WAL 的事件日志与内容寻址去重，不仅支持 2 × RTX 5070 Ti 并行调度，更保证任何论文表格中的每一次候选评估都能按 `code_hash` 精准回放复现。

---

## 11. Takeaways

- **主控进程不碰 GPU，候选代码必进独立 `spawn` 子进程**：彻底隔绝 CUDA sticky error，绝不在初始化 CUDA 后 `fork`。
- **超时必须 `start_new_session=True` + `os.killpg(..., SIGKILL)`**：连带编译与执行子进程树一并清理，防止僵尸进程吃光 16 GB 显存。
- **ACI 优先于裸 Shell**：用唯一匹配补丁 + 路径白名单封装 + 结构化错误摘要，同时提升修改准确率与安全性。
- **内容寻址工件库 + SQLite WAL 事件日志**：天然实现候选去重、零成本防重复评估与任意崩溃后的秒级断点恢复。
- **预热一次性子进程池（Warm Ephemeral Worker）**：把 `import torch` 与 CUDA 初始化时间隐藏在 LLM 推理等待期内，兼得强隔离与高吞吐。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：为什么执行 LLM 生成的 CUDA kernel 时，不能在主进程里用 `try/except` 捕获异常继续跑下一轮？
- **参考答案**：CUDA 运行时的非法访存（`cudaErrorIllegalAddress`）等设备错误对整个进程的 CUDA Context 是粘滞（sticky）的；一旦触发，同一进程后续所有 CUDA 调用都会失败，Python 层 `try/except` 无法重置坏掉的 CUDA context。必须将每次候选执行放进独立 `spawn` 子进程，崩溃后由操作系统彻底回收 context 与显存。
- **进一步追问**：为什么用 Python `multiprocessing` 的默认 `fork` 模式也不行？→ *思路*：`fork` 在父进程初始化 CUDA 后会复制不一致的驱动内部状态，NVIDIA 官方明确禁止，在子进程调用 CUDA 会直接报 `initialization error` 或死锁，必须使用 `spawn` 或独立 `subprocess.Popen`。

### Q2：预热一次性子进程池如何同时解决“强隔离”和“高冷启动开销”的矛盾？
- **参考答案**：每次运行候选代码后都销毁该子进程（绝不复用跑过候选代码的 CUDA context，保证 100% 隔离）；与此同时，后台异步提前拉起下一个干净子进程完成 `import torch` 与基础环境加载。由于 LLM API 推理耗时通常大于子进程预热时间，冷启动开销被完全掩盖在 LLM 等待窗口内。
- **进一步追问**：如果后台预热子进程提前初始化了 CUDA context，在 16 GB 显存的 RTX 5070 Ti 上要注意什么？→ *思路*：每个存活的 CUDA context 都会占用数百 MB 基础显存；预热池大小应严格限制为每卡 1 个，避免多个空闲进程挤占有限的 16 GB 显存。

### Q3：SWE-agent 的 ACI 设计理念迁移到 GPU Kernel Agent 时，最核心的三项定制是什么？
- **参考答案**：① **代码编辑接口**：用带唯一上下文匹配的局部补丁替代全文件重写或脆弱的 `sed`，并屏蔽任意文件路径访问；② **报错降噪接口**：截断海量 C++/模板级联错误，结构化提取首条根因错误与 `ptxas -v` 资源指标；③ **确定性门控接口**：把编译、隔离运行、契约校验封装为不可绕过的原子工具，不给模型修改评测脚本的权限。
- **进一步追问**：如果给 Agent 暴露了 `run_bash` 以便它自由调试，如何兼顾灵活性与防作弊？→ *思路*：即使开放受限容器内的只读探索命令，**最终进入候选档案和打分的编译/验证/计时**仍必须由容器外独立、只读挂载的官方 Harness 执行，绝不采信 Agent 自己 bash 跑出来的数字。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：双卡 2 × RTX 5070 Ti 的显存与进程隔离容量核算
假设单张 RTX 5070 Ti（16 GB）运行一个测试任务峰值需 6 GB 显存，每个独立 Python+CUDA 进程的基础 context 占用约 0.5 GB，编译 `nvcc` 进程需 2 GB 主机 RAM。若你在同一张卡上同时并行跑 3 个隔离候选 worker，会发生什么？应如何设定每卡并发度？
- **参考分析**：3 个 worker 叠加显存峰值达 $3 \times (6 + 0.5) = 19.5\,\text{GB} > 16\,\text{GB}$，不仅必然触发随机 OOM（把合法候选误判为失败），还会因共享 SM 与显存带宽导致计时彻底失真。**工程原则**：每张 GPU 同一时刻只允许 **1 个活跃评测进程**（独占设备）；利用 2 张 5070 Ti 实现 **2 路物理隔离并发**（或 1 探索 + 1 独立复测），绝不单卡超卖。

### 思考题 2：内容寻址去重与随机性测试的冲突
如果 `ArtifactStore` 严格按 `sha256(code)` 缓存了某份候选的“通过”结果，当后续我们想测试该候选是否存在**偶发并发数据竞争**（需要多次不同调度/随机种子复测）时，简单哈希缓存会带来什么隐患？如何改进缓存键？
- **参考分析**：仅用 `code_hash` 做主键会把“在测试集 A / 种子 42 下跑过一次”误当成“永久正确”，跳过后续更严格的复测。**改进**：缓存键应为复合键 `(code_hash, eval_suite_version, hardware_id, verification_tier)`——只有当代码、验证套件版本、硬件与验证层级完全一致时才直接复用缓存；当候选晋级到更深验证层级（如从 L2 快速对拍升级到 L3 `compute-sanitizer`）时，必须触发新一轮独立执行。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **SWE-agent**: John Yang et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*, NeurIPS 2024; 开源仓库 [github.com/SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent)（核心文件 `sweagent/tools/bundle.py`、`sweagent/tools/tools.py`、`sweagent/agent/agents.py`）。`[A4]`
2. **OpenHands**: All Hands AI, *OpenHands: An Open Platform for AI Software Developers*, 2024–2026; 开源仓库 [github.com/All-Hands-AI/OpenHands](https://github.com/All-Hands-AI/OpenHands)（核心文件 `openhands/events/stream.py`、`openhands/controller/agent_controller.py`、`openhands/runtime/action_execution_server.py`）。`[A5]`
3. **`robust-kbench`**: Sakana AI, *Robust Kernel Benchmark*, 2025; 开源仓库 [github.com/SakanaAI/robust-kbench](https://github.com/SakanaAI/robust-kbench)（核心文件 `robust_kbench/primitives/execute.py`、`robust_kbench/checks.py`）。`[B21]`

### 扩展阅读
4. **Anthropic Engineering**: Anthropic, *Effective Harnesses for Long-Running Agents*, 2025, `anthropic.com/engineering`。`[A3]`
5. **NVIDIA CUDA C++ Programming Guide**: Context & Multi-Process / `fork` Restrictions, `docs.nvidia.com/cuda/`。
