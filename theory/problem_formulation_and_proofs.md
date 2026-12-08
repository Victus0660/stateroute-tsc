# Formal Problem Formulation and Theoretical Proofs for `StateRoute`

> This document serves as the rigorous mathematical backbone for Sections III and IV of the IEEE Transactions on Services Computing (TSC) manuscript:
> ***State-Aware Multi-Tier Orchestration for Agentic LLM Services under End-to-End SLA and Budget Constraints***.

---

## 1. System Model and Notation

Consider a multi-tenant agentic LLM serving platform operating over discrete decision slots $t \in \{0, 1, 2, \dots, T-1\}$. The platform serves a set of tenants $\mathcal{U} = \{1, \dots, U\}$ across a heterogeneous pool of LLM/SLM serving tiers $\mathcal{M} = \{1, \dots, M\}$, ordered by increasing model capability and cost (e.g., $m=1$: 7B/8B SLM, $m=2$: 14B/32B Mid-LLM, $m=3$: 70B Large-LLM), integrated with external tool / Model Context Protocol (MCP) microservices.

### Table I: Summary of Key Notations

| Symbol | Definition |
| :--- | :--- |
| $\mathcal{U}, \mathcal{M}$ | Set of tenants ($U = |\mathcal{U}|$) and heterogeneous model tiers ($M = |\mathcal{M}|$) |
| $i \in \mathcal{I}(t)$ | Agentic workflow request arriving in slot $t$, belonging to tenant $u(i) \in \mathcal{U}$ |
| $K_i$ | Total number of reasoning-tool turns in workflow $i$ (revealed online, $K_i \le K_{\max}$) |
| $L_{i,k}, O_{i,k}$ | Prompt context length and generated output token count at turn $k$ of workflow $i$ |
| $\Delta^{\text{tool}}_{i,k}$ | Token length of external tool/MCP response appended after turn $k$ |
| $\tau^{\text{tool}}_{i,k}$ | Stochastic execution latency of external tool/MCP call after turn $k$ |
| $d_{i,k} \in [0, 1]$ | Intrinsic reasoning difficulty of turn $k$ of workflow $i$ |
| $q(d_{i,k}, m)$ | Expected step quality / success probability when turn of difficulty $d_{i,k}$ runs on tier $m$ |
| $m_{i,k} \in \mathcal{M}$ | Decision variable: model tier selected for turn $k$ of workflow $i$ |
| $c_{i,k} \in \{\text{PIN}, \text{OFF}, \text{EVICT}\}$ | Decision variable: KV-cache lifecycle action during tool pause after turn $k$ |
| $\kappa_m$ | KV-cache memory footprint per token (bytes/token) on model tier $m$ |
| $C^{\text{HBM}}_m, C^{\text{DRAM}}_m$ | Available GPU HBM and host CPU DRAM KV-cache capacity for tier $m$ |
| $B^{\text{PCIe}}_m$ | Effective HBM $\leftrightarrow$ DRAM KV transfer bandwidth for tier $m$ |
| $p^{\text{pref}}_m, p^{\text{dec}}_m, p^{\text{mem}}_m$ | Unit monetary/compute costs for prefill token, decode token, and HBM-second holding |
| $D_i, Q_i$ | End-to-end workflow deadline SLA and minimum cumulative quality SLA of workflow $i$ |
| $\bar{B}_u, \bar{\delta}_u$ | Long-term time-average budget cap and maximum tolerable SLA violation rate of tenant $u$ |
| $Z_u(t), Y_u(t)$ | Lyapunov virtual queues for tenant $u$'s monetary budget deficit and SLA violation debt |
| $V > 0$ | Lyapunov control parameter governing utility-vs-backlog trade-off |

---

## 2. Stateful Multi-Turn Execution and Cross-Tier Cache Coupling

### 2.1 Context Accumulation
In a multi-turn tool-interleaved agentic workflow $i$, the context grows monotonically across turns:
$$
L_{i,1} = L^{\text{init}}_i, \qquad L_{i,k} = L_{i,k-1} + O_{i,k-1} + \Delta^{\text{tool}}_{i,k-1} \quad \forall k \in \{2, \dots, K_i\}.
$$
Let $\Delta^{\text{new}}_{i,k} = O_{i,k-1} + \Delta^{\text{tool}}_{i,k-1}$ denote the newly appended suffix tokens at turn $k$ (with $\Delta^{\text{new}}_{i,1} = L_{i,1}$).

### 2.2 Cross-Tier KV-Cache Invalidation and Prefill Latency
Because key-value tensors are architecture- and parameter-specific, a cached KV prefix computed on tier $m_{i,k-1}$ can be reused at turn $k$ **if and only if** the workflow remains on the same model tier ($m_{i,k} = m_{i,k-1}$) and its KV state was not evicted during the preceding tool pause ($c_{i,k-1} \neq \text{EVICT}$).

Let $I^{\text{hit}}_{i,k} = \mathbb{I}(k > 1 \land m_{i,k} = m_{i,k-1})$ indicate cross-turn model affinity. The prefill (Time-to-First-Token, excluding queueing) latency $T^{\text{pref}}_{i,k}$ obeys three regimes:
$$
T^{\text{pref}}_{i,k}(m_{i,k}, m_{i,k-1}, c_{i,k-1}) =
\begin{cases}
\alpha_m \Delta^{\text{new}}_{i,k} + \gamma_m \Delta^{\text{new}}_{i,k} L_{i,k} + \beta_m, & \text{if } I^{\text{hit}}_{i,k}=1 \land c_{i,k-1}=\text{PIN} \text{ (HBM Hit)}, \\[6pt]
\dfrac{\kappa_m L_{i,k-1}}{B^{\text{PCIe}}_m} + \alpha_m \Delta^{\text{new}}_{i,k} + \gamma_m \Delta^{\text{new}}_{i,k} L_{i,k} + \beta_m, & \text{if } I^{\text{hit}}_{i,k}=1 \land c_{i,k-1}=\text{OFF} \text{ (DRAM Restore)}, \\[6pt]
\alpha_m L_{i,k} + \gamma_m L_{i,k}^2 + \beta_m, & \text{otherwise (Cold Prefill / Tier Switch)},
\end{cases}
$$
where $m = m_{i,k}$, $\alpha_m > 0$ captures linear projection FLOPs per token, $\gamma_m \ge 0$ captures quadratic attention cost, and $\beta_m > 0$ is fixed kernel launch overhead.

> **Key Structural Insight (The Routing–State Paradox):** Switching from a warm large model $m_{i,k-1}=M$ to a smaller model $m_{i,k}=1$ saves per-token decode cost but incurs a **full-context cold prefill penalty** $\alpha_1 L_{i,k} + \gamma_1 L_{i,k}^2$ AND risks evicting the warm KV prefix on tier $M$, causing a second cold prefill penalty $\alpha_M L_{i,k+1} + \gamma_M L_{i,k+1}^2$ if turn $k+1$ escalates back to tier $M$.

### 2.3 Decode, Queueing, and End-to-End Makespan
The decode duration of turn $k$ on tier $m$ under active batch concurrency $\rho_m(t)$ is:
$$
T^{\text{dec}}_{i,k} = \eta_m(\rho_m(t)) \cdot O_{i,k},
$$
where $\eta_m(\rho) = \eta_{m,0} \cdot (1 + \xi_m \max(0, \rho - \rho^*_m))$ models memory-bandwidth contention above the roofline batch threshold $\rho^*_m$. Including queueing wait $T^{\text{wait}}_{i,k}$ and external tool execution latency $\tau^{\text{tool}}_{i,k}$ (for $k < K_i$), the end-to-end makespan of workflow $i$ is:
$$
T^{\text{e2e}}_i = \sum_{k=1}^{K_i} \left( T^{\text{wait}}_{i,k} + T^{\text{pref}}_{i,k} + T^{\text{dec}}_{i,k} \right) + \sum_{k=1}^{K_i - 1} \tau^{\text{tool}}_{i,k}.
$$

### 2.4 Workflow Quality, Monetary Cost, and SLA Indicator
The expected cumulative workflow quality is modeled as the multiplicative (or log-additive) step reliability:
$$
\mathcal{Q}_i = \prod_{k=1}^{K_i} q(d_{i,k}, m_{i,k}) \quad \Longleftrightarrow \quad \ln \mathcal{Q}_i = \sum_{k=1}^{K_i} \ln q(d_{i,k}, m_{i,k}).
$$
Workflow $i$ violates its end-to-end SLA ($\mathbb{I}^{\text{viol}}_i = 1$) if either $T^{\text{e2e}}_i > D_i$ or $\mathcal{Q}_i < Q_i$.

The monetary/compute cost of turn $k$ combines prefill compute (proportional to effective prefilled tokens $\tilde{L}_{i,k}$), decode compute, and tool-pause HBM holding cost:
$$
e_{i,k}(m_{i,k}, c_{i,k}) = p^{\text{pref}}_m \tilde{L}_{i,k} + p^{\text{dec}}_m O_{i,k} + p^{\text{mem}}_m \kappa_m L^{\text{end}}_{i,k} \tau^{\text{tool}}_{i,k} \mathbb{I}(c_{i,k}=\text{PIN}) + p^{\text{off}}_m \kappa_m L^{\text{end}}_{i,k} \mathbb{I}(c_{i,k}=\text{OFF}),
$$
where $L^{\text{end}}_{i,k} = L_{i,k} + O_{i,k}$ and $\tilde{L}_{i,k} = \Delta^{\text{new}}_{i,k}$ on HBM/DRAM cache hit vs. $\tilde{L}_{i,k} = L_{i,k}$ on cold prefill.

---

## 3. Stochastic Online Optimization Problem ($\mathcal{P}1$)

Let $R_i$ denote the service revenue/utility earned when workflow $i$ satisfies its end-to-end SLA ($T^{\text{e2e}}_i \le D_i$ and $\mathcal{Q}_i \ge Q_i$). In slot $t$, let $E_u(t) = \sum_{i \in \mathcal{I}_u(t)} \sum_{k=1}^{K_i} e_{i,k}$ be tenant $u$'s total cost, and $v_u(t) = \frac{1}{|\mathcal{I}_u(t)|} \sum_{i \in \mathcal{I}_u(t)} \mathbb{I}^{\text{viol}}_i$ (or total violations $\sum_{i \in \mathcal{I}_u(t)} \mathbb{I}^{\text{viol}}_i$) be tenant $u$'s SLA violations. Define per-slot net system utility:
$$
U(t) = \sum_{u \in \mathcal{U}} \sum_{i \in \mathcal{I}_u(t)} \left[ R_i (1 - \mathbb{I}^{\text{viol}}_i) - \lambda_e \sum_{k=1}^{K_i} e_{i,k} \right].
$$

We formulate the **State-Aware Multi-Tier Agentic Orchestration Problem ($\mathcal{P}1$)**:
$$
\begin{aligned}
(\mathcal{P}1): \quad \max_{\{\mathbf{m}(t), \mathbf{c}(t), \boldsymbol{\pi}(t)\}} \quad & \liminf_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \mathbb{E}[U(t)] \\
\text{subject to} \quad
& \text{(C1) } \limsup_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \mathbb{E}[E_u(t)] \le \bar{B}_u, \quad \forall u \in \mathcal{U}, \\
& \text{(C2) } \limsup_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \mathbb{E}[v_u(t)] \le \bar{\delta}_u, \quad \forall u \in \mathcal{U}, \\
& \text{(C3) } \sum_{i \in \mathcal{A}_m(t)} \kappa_m L^{\text{active}}_i(t) + \sum_{i \in \mathcal{P}_m(t)} \kappa_m L^{\text{pin}}_i(t) \le C^{\text{HBM}}_m, \quad \forall m \in \mathcal{M}, \forall t, \\
& \text{(C4) } \sum_{i \in \mathcal{O}_m(t)} \kappa_m L^{\text{off}}_i(t) \le C^{\text{DRAM}}_m, \quad \forall m \in \mathcal{M}, \forall t, \\
& \text{(C5) } m_{i,k} \in \mathcal{M}, \quad c_{i,k} \in \{\text{PIN}, \text{OFF}, \text{EVICT}\}, \quad \forall i, k,
\end{aligned}
$$
where $\mathcal{A}_m(t)$, $\mathcal{P}_m(t)$, and $\mathcal{O}_m(t)$ are the sets of actively executing, HBM-pinned (tool-paused), and DRAM-offloaded workflows on tier $m$ at time $t$, and $\boldsymbol{\pi}(t)$ is the slack-aware scheduling priority order.

---

## 4. Theoretical Analysis and Proofs

### Theorem 1 (NP-Hardness of Offline Joint Orchestration)
**Statement.** Even in the offline deterministic single-slot setting ($T=1$) with known turn counts $K_i$, difficulties $d_{i,k}$, and tool latencies $\tau^{\text{tool}}_{i,k}$, problem $\mathcal{P}1$ is **NP-hard**.

**Proof.** We establish a polynomial-time Karp reduction from the **Multiple-Choice Multidimensional Knapsack Problem (MMKP)**, which is well-known to be strongly NP-hard.
Consider an arbitrary MMKP instance with $N$ disjoint groups of items $\mathcal{G}_1, \dots, \mathcal{G}_N$, where each group $\mathcal{G}_i$ has $M$ candidate items $j \in \{1, \dots, M\}$, each item $(i, j)$ has profit $w_{i,j} \ge 0$ and $D$-dimensional resource consumption vector $(r^{(1)}_{i,j}, \dots, r^{(D)}_{i,j}) \ge \mathbf{0}$, and the knapsack has capacity vector $(C^{(1)}, \dots, C^{(D)})$. The goal is to pick exactly one item per group to maximize $\sum_{i=1}^N w_{i, j_i}$ subject to $\sum_{i=1}^N r^{(d)}_{i, j_i} \le C^{(d)}$ for all $d=1,\dots,D$.

Construct an instance of offline $\mathcal{P}1$ with $D=2$ resource constraints (total monetary budget $\bar{B}$ and HBM memory capacity $C^{\text{HBM}}$, noting that 2-dimensional MMKP is already NP-hard):
1. Create $N$ single-tenant workflows $i \in \{1, \dots, N\}$, each with $K_i = 2$ turns and identical tool pause $\tau^{\text{tool}}_{i,1} = 1$.
2. Fix $c_{i,1} = \text{PIN}$ and $m_{i,2} = m_{i,1}$ (by setting cold-prefill penalty $\alpha_m \to \infty$ if $m_{i,2} \neq m_{i,1}$), so choosing a policy for workflow $i$ reduces to choosing a single model tier $j = m_{i,1} \in \{1, \dots, M\}$.
3. Set tier-dependent cost $e_i(j) = r^{(1)}_{i,j}$, HBM KV footprint $\kappa_j L_i = r^{(2)}_{i,j}$, utility $R_i(1-\mathbb{I}^{\text{viol}}_i) - \lambda_e e_i(j) = w_{i,j}$, budget $\bar{B} = C^{(1)}$, and aggregate HBM limit $C^{\text{HBM}} = C^{(2)}$ (with slack deadlines $D_i = \infty$ and $\bar{\delta} = 1$).
4. This construction takes $O(NM)$ time. A feasible tier assignment $\{m_{i,1}\}_{i=1}^N$ achieves objective value $\ge W$ in $\mathcal{P}1$ **if and only if** selecting item $j_i = m_{i,1}$ from group $\mathcal{G}_i$ achieves profit $\ge W$ in the 2D-MMKP instance.
Hence, offline $\mathcal{P}1$ is NP-hard. $\blacksquare$

---

### 4.2 Lyapunov Drift-Plus-Penalty Transformation

To satisfy long-term stochastic constraints (C1) and (C2) without requiring prior knowledge of future workflow arrival distributions, we introduce two virtual queues per tenant $u \in \mathcal{U}$, initialized at $Z_u(0) = 0, Y_u(0) = 0$:
$$
Z_u(t+1) = \max\left( Z_u(t) + E_u(t) - \bar{B}_u,\; 0 \right),
$$
$$
Y_u(t+1) = \max\left( Y_u(t) + v_u(t) - \bar{\delta}_u,\; 0 \right).
$$
Let $\boldsymbol{\Theta}(t) = (\mathbf{Z}(t), \mathbf{Y}(t))$ denote the concatenated virtual queue backlog vector. By Neely's queueing stability theorem, if $\boldsymbol{\Theta}(t)$ is **mean-rate stable**, i.e., $\lim_{T\to\infty} \frac{\mathbb{E}[\|\boldsymbol{\Theta}(T)\|_1]}{T} = 0$, then constraints (C1) and (C2) are strictly satisfied.

Define the quadratic Lyapunov function and one-slot conditional Lyapunov drift:
$$
\mathcal{L}(\boldsymbol{\Theta}(t)) \triangleq \frac{1}{2} \sum_{u \in \mathcal{U}} \left( Z_u(t)^2 + \omega_y Y_u(t)^2 \right),
$$
$$
\Delta(\boldsymbol{\Theta}(t)) \triangleq \mathbb{E}\left[ \mathcal{L}(\boldsymbol{\Theta}(t+1)) - \mathcal{L}(\boldsymbol{\Theta}(t)) \;\middle|\; \boldsymbol{\Theta}(t) \right],
$$
where $\omega_y > 0$ is a dimensional scaling factor balancing monetary units and SLA violation counts.

**Lemma 1 (One-Slot Drift-Plus-Penalty Upper Bound).** Under any feasible control policy, for every slot $t$ and parameter $V > 0$:
$$
\Delta(\boldsymbol{\Theta}(t)) - V \cdot \mathbb{E}[U(t) \mid \boldsymbol{\Theta}(t)]
\le B - V \cdot \mathbb{E}[U(t) \mid \boldsymbol{\Theta}(t)] + \sum_{u \in \mathcal{U}} Z_u(t) \mathbb{E}[E_u(t) - \bar{B}_u \mid \boldsymbol{\Theta}(t)] + \sum_{u \in \mathcal{U}} \omega_y Y_u(t) \mathbb{E}[v_u(t) - \bar{\delta}_u \mid \boldsymbol{\Theta}(t)],
$$
where the finite constant $B$ is:
$$
B \triangleq \frac{1}{2} \sum_{u \in \mathcal{U}} \left( \max(E^{\max}_u, \bar{B}_u)^2 + \omega_y \max(v^{\max}_u, \bar{\delta}_u)^2 \right) < \infty.
$$
*Proof.* Using the elementary inequality $(\max(a + b - c, 0))^2 \le a^2 + (b - c)^2 + 2a(b - c)$ for $a \ge 0$, we apply it to both $Z_u(t+1)^2 - Z_u(t)^2$ and $Y_u(t+1)^2 - Y_u(t)^2$, divide by $2$, sum over $u \in \mathcal{U}$, take conditional expectation given $\boldsymbol{\Theta}(t)$, and subtract $V \mathbb{E}[U(t) \mid \boldsymbol{\Theta}(t)]$. Boundedness of $E_u(t) \le E^{\max}_u$ and $v_u(t) \le v^{\max}_u$ (since per-slot arrivals and context lengths are finite) yields $B < \infty$. $\blacksquare$

#### Per-Slot Online Subproblem (`StateRoute-Opt`)
Minimizing the right-hand side of Lemma 1 in each slot $t$ decomposes across active workflows into minimizing the **Lyapunov-weighted effective cost** for each workflow $i$ (belonging to tenant $u = u(i)$):
$$
\min_{\mathbf{m}_i, \mathbf{c}_i} \; \underbrace{(V \lambda_e + Z_u(t)) \sum_{k=1}^{K_i} e_{i,k}}_{\text{Budget-shadow-priced cost}} + \underbrace{(V R_i + \omega_y Y_u(t)) \cdot \mathbb{P}(\text{SLA Violation}_i)}_{\text{SLA-debt-weighted risk}},
$$
subject to instantaneous HBM/DRAM capacities (C3)–(C4). Notice the intuitive economic interpretation:
- When tenant $u$ overspends its budget ($Z_u(t)$ rises), `StateRoute-Opt` automatically shifts non-critical turns toward SLMs and more aggressive DRAM offloading/eviction.
- When tenant $u$ accumulates SLA violations ($Y_u(t)$ rises), `StateRoute-Opt` automatically prioritizes high-capability tiers, preserves HBM KV caches during short tool calls, and boosts slack priority.

---

### 4.3 Cache-Aware Switching-Cost Dynamic Programming (Inner Solver)

At turn $k$ of workflow $i$ with observed history $(m_{i,k-1}, c_{i,k-1})$, current context length $L_{i,k}$, remaining deadline slack $S_{i,k} = D_i - t^{\text{elapsed}}_{i,k}$, and remaining quality log-margin $G_{i,k} = \ln Q_i - \sum_{j=1}^{k-1} \ln q(d_{i,j}, m_{i,j})$:

Define the lookahead DP state over horizon $h \in \{0, 1, \dots, H-1\}$ as $\sigma = (m_{\text{prev}}, s_{\text{prev}}) \in \mathcal{M} \times \{\text{PIN}, \text{OFF}, \text{EVICT}\}$. Let $\phi_u(t) = V \lambda_e + Z_u(t)$ and $\psi_u(t) = V R_i + \omega_y Y_u(t)$. The Bellman recursion is:
$$
J_h(m_{\text{prev}}, s_{\text{prev}}) = \min_{m \in \mathcal{M},\; c \in \mathcal{C}_{\text{feas}}(m)} \left\{ \underbrace{\phi_u(t) \cdot \hat{e}_{i, k+h}(m, c \mid m_{\text{prev}}, s_{\text{prev}}) + \psi_u(t) \cdot \Delta r_{i, k+h}(m, c \mid S_{i,k}, G_{i,k})}_{\text{Immediate stage cost + incremental SLA risk}} + \gamma_{\text{disc}} \cdot J_{h+1}(m, c) \right\},
$$
with terminal condition $J_H(\cdot, \cdot) = 0$, where $\mathcal{C}_{\text{feas}}(m) \subseteq \{\text{PIN}, \text{OFF}, \text{EVICT}\}$ excludes $\text{PIN}$ when tier $m$'s HBM exceeds watermark $\theta^{\text{HBM}}$ and excludes $\text{OFF}$ when DRAM exceeds $\theta^{\text{DRAM}}$.

**Closed-Form Tool-Pause KV Lifecycle Threshold Rule:**
For a fixed next-turn return probability $p_{\text{stay}} = \mathbb{P}(m_{i,k+1} = m_{i,k})$ and predicted tool duration $\hat{\tau}^{\text{tool}}_{i,k}$:
- **Pin-HBM vs. Offload-DRAM**: Pinning is strictly preferred over offloading iff the HBM holding cost is less than the DRAM offload + restore latency/cost penalty:
  $$
  \phi_u(t) p^{\text{mem}}_m \kappa_m L^{\text{end}}_{i,k} \hat{\tau}^{\text{tool}}_{i,k} \;<\; \phi_u(t) p^{\text{off}}_m \kappa_m L^{\text{end}}_{i,k} + p_{\text{stay}} \cdot \mu^{\text{lat}}_{i,k} \frac{\kappa_m L^{\text{end}}_{i,k}}{B^{\text{PCIe}}_m},
  $$
  yielding the clean threshold $\hat{\tau}^{\text{tool}}_{i,k} < \tau^*_{\text{pin}\leftrightarrow\text{off}}(m, Z_u, Y_u, S_{i,k})$.
- **Offload-DRAM vs. Evict**: Offloading is preferred over eviction iff expected restore cost is lower than expected cold-prefill recomputation cost:
  $$
  \phi_u(t) p^{\text{off}}_m \kappa_m L^{\text{end}}_{i,k} + p_{\text{stay}} \mu^{\text{lat}}_{i,k} \frac{\kappa_m L^{\text{end}}_{i,k}}{B^{\text{PCIe}}_m} \;<\; p_{\text{stay}} \left[ \phi_u(t) p^{\text{pref}}_m L^{\text{end}}_{i,k} + \mu^{\text{lat}}_{i,k} (\alpha_m L^{\text{end}}_{i,k} + \gamma_m (L^{\text{end}}_{i,k})^2) \right],
  $$
  where $\mu^{\text{lat}}_{i,k}$ is the marginal SLA latency risk sensitivity with respect to remaining slack $S_{i,k}$.

---

### Theorem 2 ($[O(1/V), O(V)]$ Optimality and Strong Stability)
**Statement.** Assume workflow arrivals are i.i.d. (or finite-state ergodic Markovian) across slots, and Slater's interior-point condition holds: there exists a stationary randomized policy $\pi^{\text{stat}}$ and slack $\epsilon_0 > 0$ such that $\mathbb{E}[E_u^{\pi^{\text{stat}}}(t)] \le \bar{B}_u - \epsilon_0$ and $\mathbb{E}[v_u^{\pi^{\text{stat}}}(t)] \le \bar{\delta}_u - \epsilon_0$ for all $u \in \mathcal{U}$. Let $U^*$ be the optimal time-average utility of $\mathcal{P}1$. Then under `StateRoute-Opt`:
1. **(Utility Optimality Gap)**
   $$
   \liminf_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \mathbb{E}[U(t)] \;\ge\; U^* - \frac{B}{V}.
   $$
2. **(Strong Queue Stability & SLA/Budget Feasibility)**
   $$
   \limsup_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \sum_{u \in \mathcal{U}} \mathbb{E}\left[ Z_u(t) + \omega_y Y_u(t) \right] \;\le\; \frac{B + V(U_{\max} - U^{\pi^{\text{stat}}})}{\epsilon_0}.
   $$
   Consequently, constraints (C1) and (C2) are strictly satisfied as $T \to \infty$.

**Proof.**
Since `StateRoute-Opt` minimizes the right-hand side of Lemma 1 over all feasible instantaneous actions, its value is no larger than that of any stationary randomized policy $\pi^*_\delta$ that achieves utility $U^* - \delta$ while satisfying $\mathbb{E}[E_u(t)] \le \bar{B}_u$ and $\mathbb{E}[v_u(t)] \le \bar{\delta}_u$. Substituting $\pi^*_\delta$ into Lemma 1 and letting $\delta \to 0$:
$$
\Delta(\boldsymbol{\Theta}(t)) - V \mathbb{E}[U(t) \mid \boldsymbol{\Theta}(t)] \le B - V U^*.
$$
Taking unconditional expectations and summing from $t=0$ to $T-1$:
$$
\mathbb{E}[\mathcal{L}(\boldsymbol{\Theta}(T))] - \mathbb{E}[\mathcal{L}(\boldsymbol{\Theta}(0))] - V \sum_{t=0}^{T-1} \mathbb{E}[U(t)] \le T B - T V U^*.
$$
Since $\mathcal{L}(\boldsymbol{\Theta}(T)) \ge 0$ and $\mathcal{L}(\boldsymbol{\Theta}(0)) = 0$, dividing both sides by $V T$ and taking $\liminf_{T\to\infty}$ yields Part (1):
$$
\liminf_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \mathbb{E}[U(t)] \ge U^* - \frac{B}{V}.
$$

For Part (2), substitute the Slater policy $\pi^{\text{stat}}$ into Lemma 1:
$$
\Delta(\boldsymbol{\Theta}(t)) - V \mathbb{E}[U(t) \mid \boldsymbol{\Theta}(t)] \le B - V U^{\pi^{\text{stat}}} - \epsilon_0 \sum_{u \in \mathcal{U}} \left( Z_u(t) + \omega_y Y_u(t) \right).
$$
Taking expectations, summing over $t = 0, \dots, T-1$, noting $\mathbb{E}[U(t)] \le U_{\max}$ and $\mathcal{L}(\boldsymbol{\Theta}(T)) \ge 0$:
$$
\epsilon_0 \sum_{t=0}^{T-1} \sum_{u \in \mathcal{U}} \mathbb{E}[Z_u(t) + \omega_y Y_u(t)] \le T B + T V (U_{\max} - U^{\pi^{\text{stat}}}).
$$
Dividing by $\epsilon_0 T$ and taking $\limsup_{T\to\infty}$ establishes Part (2). Since time-average backlog is uniformly bounded, $\lim_{T\to\infty} \mathbb{E}[\|\boldsymbol{\Theta}(T)\|_1]/T = 0$, proving mean-rate stability and strict satisfaction of (C1) and (C2). $\blacksquare$

---

### Theorem 3 (Polynomial-Time Per-Turn Complexity)
**Statement.** For each arriving workflow turn $k$ with lookahead horizon $H$, $|\mathcal{M}| = M$ model tiers, and $|\mathcal{C}| = 3$ KV lifecycle actions, `StateRoute-Opt` executes in $O(H M^2)$ time and $O(M)$ space. Including slack-aware priority queue insertion across $N_{\text{act}}$ active workflows, total control-plane latency is $O(H M^2 + \log N_{\text{act}})$.

**Proof.** At each DP stage $h \in \{0, \dots, H-1\}$, there are $3M$ states $(m_{\text{prev}}, s_{\text{prev}})$. However, by the closed-form threshold rule in Section 4.3, for any candidate next model $m \in \mathcal{M}$, the optimal KV action $c^*(m)$ is determined in $O(1)$ time without enumerating future $c$ independently of $m$. Thus, computing all $3M$ Bellman values per stage requires at most $3M \cdot M = 3M^2$ transitions. Over $H$ stages, total operations are $O(H M^2)$. Priority insertion into a binary min-heap of active workflows ordered by effective slack takes $O(\log N_{\text{act}})$. For typical deployments ($M \le 4, H \le 3$), $3 H M^2 \le 144$ scalar operations (< 0.1 ms in Python/C++). $\blacksquare$

---

### Theorem 4 (Robustness under Bounded Prediction Error)
**Statement.** Suppose the online step-difficulty and tool-latency predictors incur bounded estimation errors $|\hat{d}_{i,k} - d_{i,k}| \le \epsilon_d$ and $|\hat{\tau}^{\text{tool}}_{i,k} - \tau^{\text{tool}}_{i,k}| \le \epsilon_\tau$, and the quality and cost functions are Lipschitz continuous with constants $L_q$ and $L_\tau$. Then `StateRoute-Opt` is an additive $C_{\text{err}}$-approximation to the exact drift-plus-penalty minimizer per slot, where $C_{\text{err}} = O(V L_q \epsilon_d + (V + \bar{Z}) L_\tau \epsilon_\tau)$, and achieves:
$$
\liminf_{T \to \infty} \frac{1}{T} \sum_{t=0}^{T-1} \mathbb{E}[U(t)] \;\ge\; U^* - \frac{B + C_{\text{err}}}{V}.
$$

**Proof.** Let $a^*(t)$ be the exact minimizer of the true per-slot drift-plus-penalty expression $f_t(a)$ and $\hat{a}(t)$ be the minimizer of the predicted expression $\hat{f}_t(a)$. By Lipschitz continuity, $|\hat{f}_t(a) - f_t(a)| \le \frac{1}{2} C_{\text{err}}$ for all feasible $a$. Therefore:
$$
f_t(\hat{a}(t)) \le \hat{f}_t(\hat{a}(t)) + \frac{C_{\text{err}}}{2} \le \hat{f}_t(a^*(t)) + \frac{C_{\text{err}}}{2} \le f_t(a^*(t)) + C_{\text{err}}.
$$
Substituting this $C_{\text{err}}$-approximate minimizer bound into Lemma 1 replaces the constant $B$ with $B + C_{\text{err}}$. Repeating the telescoping sum argument of Theorem 2 directly yields the stated utility bound. $\blacksquare$
