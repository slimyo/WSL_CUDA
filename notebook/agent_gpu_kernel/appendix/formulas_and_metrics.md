# 重要数学公式与指标速查表

所有公式均兼容 Obsidian LaTeX，标注出处章节便于回溯完整推导与手算示例。

## 1. Agent Loop、上下文成本与搜索效率（Ch01、Ch02、Ch04）

- **POMDP 受控状态转移（Ch01）**：
  $$c_t = \mathcal{C}(h_t, \mathcal{M}_{\text{ext}}), \qquad a_{t+1} \sim \pi_\theta(\cdot \mid c_t), \qquad (s_{t+1}, o_{t+1}) = \mathcal{E}(s_t, a_{t+1})$$
- **无压缩 vs 压缩上下文累计输入 Token（Ch01）**：
  $$C_{\text{in}}^{\text{naive}}(T) = T L_0 + \frac{T(T-1)}{2}\bar{\Delta} = O(T^2\bar{\Delta}) \quad\text{vs}\quad C_{\text{in}}^{\text{compact}}(T) \le T \cdot L_{\text{cap}} = O(T)$$
- **多轮条件修复累计成功率（Ch01）**：
  $$P(\text{success} \le T) = 1 - \prod_{t=1}^{T}(1 - p_t)$$
- **预热一次性子进程池有效耗时（Ch02）**：
  $$T_{\text{effective}} = \max(t_{\text{LLM}},\ t_{\text{spawn}}) + t_{\text{compile}} + t_{\text{eval}}$$
- **短路门控单轮闭环耗时（Ch03）**：
  $$T_{\text{iter}} = t_{\text{LLM}} + t_{\text{compile}} + \mathbb{I}_{\text{comp}} \cdot t_{\text{oracle}} + \mathbb{I}_{\text{corr}} \cdot t_{\text{perf}}$$
- **Best-of-N 极值命中概率（Ch04）**：
  $$P(S_{\max}^{(N)} > s) = 1 - [F(s)]^N$$
- **MCTS UCT（UCB1）打分（Ch04）**：
  $$\text{UCT}(v') = \frac{W(v')}{N(v')} + c \sqrt{\frac{\ln N(v)}{N(v')}}$$

## 2. 验证、防作弊与浮点误差（Ch07、Ch08）

- **二进制树归约浮点最坏相对误差界（Ch07）**：
  $$|\hat{S}_{\text{tree}} - S| \le \gamma_{\lceil \log_2 D \rceil + 1} \sum_{j=1}^{D} x_j^2, \qquad \gamma_n = \frac{n u}{1 - n u}$$
- **变异杀死率（Ch07）**：
  $$\text{Mutation Score} = \frac{\text{被 Oracle 拦截的非等价变异体数}}{\text{总非等价变异体数}}$$
- **分层验证漏斗期望总耗时（Ch07）**：
  $$T_{\text{funnel}} = N\left[t_1 + (1 - r_1) t_2 + \alpha t_3\right]$$
- **多候选搜索下作弊逃逸放大概率（Ch08）**：
  $$P(\text{at least 1 hack escapes}) = 1 - (1 - \text{FPR})^{N_0} \approx 1 - e^{-N_0 \cdot \text{FPR}}$$

## 3. 性能测量、Roofline 与多维泛化（Ch05、Ch10、Ch11）

- **联合达标率 $\text{fast}_p$（Ch03 / Ch10）**：
  $$\text{fast}_p = \frac{1}{M}\sum_{i=1}^{M} \mathbb{I}\!\left(\text{correct}_i = 1 \;\land\; \frac{T_{\text{base}, i}}{T_{\text{cand}, i}} > p\right)$$
- **几何平均加速比 vs 加权总耗时加速比（Ch10）**：
  $$\text{Geomean}(s) = \exp\!\left(\frac{1}{M}\sum_{i=1}^{M}\ln s_i\right), \qquad S_{\text{total}} = \frac{\sum_{i=1}^{M} w_i T_{\text{base}, i}}{\sum_{i=1}^{M} w_i T_{\text{cand}, i}}$$
- **Roofline SOL 理论最小耗时与 Capability（Ch05）**：
  $$T_{\text{SOL}} = \max\!\left(\frac{W}{P_{\text{peak}}},\ \frac{Q_{\min}}{B_{\text{peak}}}\right), \qquad \text{Capability} = \frac{T_{\text{SOL}}}{T_{\text{meas}}}$$
- **对数泛化差距与加速覆盖率（Ch11）**：
  $$\Delta_{\text{gen}}(k) = \ln\!\left(\frac{G_{\text{dev}}(k)}{G_{\text{ood}}(k)}\right), \qquad \text{Coverage}_\tau(k) = \frac{1}{|\mathcal{S}_{\text{ood}}|}\sum_{s \in \mathcal{S}_{\text{ood}}} \mathbb{I}\!\left(\text{correct}(k, s) = 1 \;\land\; \text{speedup}(k, s) \ge \tau\right)$$
- **选择偏差 / Winner's Curse 期望高估（Ch11）**：
  $$\mathbb{E}\!\left[\max_{1 \le i \le N} (\mu + \epsilon_i)\right] \approx \mu + \sigma\sqrt{2\ln N}$$

## 4. 强化学习与 RLVR（Ch06）

- **GRPO 组相对优势与目标函数（Ch06）**：
  $$\hat{A}_i = \frac{R_i - \operatorname{mean}(R_1, \dots, R_G)}{\operatorname{std}(R_1, \dots, R_G) + \delta}$$
  $$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \left[\frac{1}{|o^{(i)}|}\sum_{t=1}^{|o^{(i)}|} \min\!\Big(r_{i,t}(\theta)\hat{A}_i,\ \text{clip}(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_i\Big) - \beta\,\mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right]$$
