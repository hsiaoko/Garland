# AGQ-GraphRAG 架构设计

> 基于 NSFC 申请书（`references/main.pdf`）的核心思想，将 GraphRAG 从
> "检索事实 → 生成答案"升级为 **"提出候选 → 分类型核查 → 反馈修正 → 答案综合"**
> 的可信分析框架。本文档把论文概念映射到本项目的具体实现。

## 1. 从 GraphRAG 到 AGQ

| | 传统 GraphRAG（我们目前的实现） | AGQ-GraphRAG（目标） |
|---|---|---|
| 问题类型 | 事实型问答（事实在数据中） | 描述 / 诊断 / 预测 / 处方（结论需计算形成） |
| 核心动作 | 检索 + 生成 | Int → Plan → {Ret ∪ (Ind → Ver)}* → Syn |
| 中间表示 | 无（chunk 直接进 prompt） | 分析规则基元 μ（GAR 骨架 + 核查语义） |
| 答案形态 | 自然语言文本 | (a_τ, E, C, ℓ)：类型化结论 + 证据 + 计算过程 + 可信等级 |
| 正确性 | LLM judge 事后评判 | 每个结论在生成前已通过数据核查（Ver） |
| 终止条件 | 单次检索 | 预算约束下的受控迭代（Ctrl_B） |

## 2. 总体架构

```
                 ┌──────────────── 大模型分析控制层 ────────────────┐
  自然语言问题 →  │ Int 问题理解 → Plan 目标分解 → Ind 候选构造       │
                 │      ↑                                  │       │
                 │      │        候选状态/修正约束反馈      ▼       │
                 │      └──── 反馈修正 ← 状态管理 ←────────┘       │
                 │                 │ 仅接受已验证结论               │
  可信答案 ←──── │ Syn 答案综合（a_τ, E, C, ℓ）                     │
                 └─────────────────────────────────────────────────┘
                        │ 候选送检 ▲ 核查结果（支持/反例/未知）
                 ┌─────── 数据库检索/挖掘层 ───────────────────────┐
                 │ Ret: 图结构检索 / 属性检索 / 文本检索（现有）     │
                 │ Ver: 图模式匹配 + 分析算子 + 反例检验            │
                 └─────────────────────────────────────────────────┘
                        │
        ┌───────────────┼────────────────────┐
   FinReflectKG     chunk 向量索引        MatrixGraph/CSR
   （CSR 边属性）   （bge-m3-chunks-1024）  （图遍历内核）
```

管理调度（Ctrl_B）贯穿全程：候选优先级排序、低价值分支剪枝、
计算复用（中间结果存储）、预算内推理终止。

## 3. 核心数据结构

### 3.1 分析规则基元（`agq/primitive.py`）

规则形式与两篇论文的 preliminaries 严格对齐：

- **GAR**（Fan, Fu, Jin, Lu, Tian. *Discovering Association Rules from Big
  Graphs*. PVLDB 15(7), 2022, §2）：φ = Q[x̄](X → p₀)，Q 是图模式，
  X 是谓词合取（前提），p₀ 是单个谓词（结论）；
- **谓词语法**（Deng, Fan, Lu, Luo, Zhu. *Deep and Collective Entity
  Resolution in Parallel*. ICDE 2022, §2，MD 的谓词定义）：
  `p ::= t.A = c | t.A = s.B | t.A ≈ s.B`（我们扩展了对常量的相似谓词
  `t.A ≈ c`，对应 GAR 的 ML 谓词 M）。

**数据模型**：KG 是一个三元组表（边关系）
`R(entity, entity_type, relationship, target, target_type, ticker, year,
start_date, end_date, source_file, page_id, chunk_id, chunk_text)`。
元组变量 t, s 遍历 R 的行（每行 = 一条边）；图模式的拓扑边就是
等值连接谓词 `t.target = s.entity`。

**谓词五种形态**（`Predicate.kind`）：

| kind | 形式 | 含义 | 求值（骨架实现） |
|---|---|---|---|
| eq_const | `t.A = c` | 常量谓词 | 年份/页码数值等值；ticker/关系/类型归一等值；实体名归一包含 |
| eq_var | `t.A = s.B` | 变量谓词（连接/拓扑） | 两行属性归一等值（join） |
| sim_const | `t.A ≈ c` | 相似谓词（ML 谓词的骨架） | 常量内容词对行属性文本的词法重合 |
| sim_var | `t.A ≈ s.B` | 相似连接谓词 | 两行属性内容词重合 |
| attr_exists | `t.A` | 属性存在谓词 | 行属性非空 |

**语义**（Fan et al. §2）：赋值 h 把元组变量映射为 R 的行；h ⊨ X 当且仅当
X 的全部谓词成立；support = |{h ⊨ X ∧ p₀}| / |匹配域|，
confidence = |X ∧ p₀| / |X|（CorrelateOperator 原生实现此定义）。

**两类形式对象（不是所有查询都是 X → Y）**：

1. **规则（泛化性断言）**：φ = Q[x̄](X → p₀)——有结论谓词，要对匹配总体
   过 support/confidence 两道关。仅用于 association/general（诊断型的
   假设验证）与 contribute；
2. **求值查询（存在性/事实断言）**：ψ = Q[x̄](X)——**只有 X，没有 p₀**。
   答案不是"规则成立与否"，而是**满足 X 的赋值 h 本身**：
   h(m).value 是数值（numeric_lookup/comparison 查指标表
   M(ticker, metric, year, value, unit)；指标表落空时回退 **C 通道**——
   chunk 词法锁定 + 金额抽取 + LLM 仲裁的叙述数值，confidence 0.8 档）、
   h(t).target 是实体（fact_lookup）、命中记录本身是存在性确认
   （existential）。
   X 必要且充分。例：

   ```
   ψ = Q[m](m.ticker = 'AIG' ∧ m.metric ≈ 'pre-tax loss' ∧ m.year = 2023)
       → answer = h(m).value
   ψ = Q[m1,m2](m1.ticker = 'CSCO' ∧ m1.metric ≈ 'apjc' ∧ m1.year = 2023
              ∧ m2.metric ≈ 'apjc' ∧ m2.year = 2024 ∧ m1.ticker = m2.ticker)
       → answer = h(m2).value − h(m1).value
   ```

   这与 GAR 框架自洽：GAR 的 A-relevance 要求 p₀ 是"用户关心的结论"；
   没有结论要检验时做的就是图模式匹配——是 query，不是 rule。
   行为层早已如此（数值/事实通道跳过 Ind、不算 support/confidence），
   表示层现在对齐：gar_str() 按有无 y_predicate 分别渲染 φ / ψ 形态。

**方向假设的正确形式**：诊断型的方向对假设是两条同 X、异 p₀ 的 GAR——

```
φ₁ = Q[t]( t.entity ≈ 'interest rate hedging'
         ∧ t.target ≈ 'policyholder benefits and claims'
         ∧ t.year = 2021
         → t.relationship = 'negatively_impacts' )
φ₂ = Q[t]( 同 X → t.relationship = 'increase' )
```

方向只出现在 p₀ 的关系常量里，X 保持无方向（X 选题群：话题+对象+时间，
p₀ 测方向）。反循环约束（Fan et al. §3：p₀ 不得在 X 中）：p₀ 测方向关系时，
图模式不得预绑定该关系（verifier 有 anti-circularity 防护，自动放宽）。

落地为：

```python
@dataclass
class RulePrimitive:
    # g = ⟨qi, Y⟩：问题语境
    query: str               # 原始问题（或其子目标）
    target: str              # Y：分析目标（NL 摘要）

    # ϕ = Q[x̄](X → p₀)：GAR 骨架
    premise: str             # X 的 NL 摘要（gloss，不参与判定）
    x_predicates: list       # X：谓词合取 [Predicate, ...]
    y_predicate: Predicate   # p₀：结论谓词（单个）
    variables: list          # x̄：元组变量（["t"] / ["t0","t1"]）
    graph_pattern: dict      # Q[x̄] 的可执行形态（source/relationship/edges）

    # Ω = ⟨O, M, T, C⟩：适用范围
    scope: dict              # O 对象范围 / M 指标 / T 时间窗口 / C 约束

    # ν：分析语义（算子 + 成立条件）
    operator: str            # aggregate / compare / correlate / fact_lookup / ...
    validity: dict           # 成立条件（如 min_support, min_confidence）

    # Π：证据轨迹（Ver 回填）
    evidence: EvidenceTrail  # 支持实例 / 反例 / 未知、支持度、置信度

    # s：生命周期状态
    status: CandidateStatus  # PROPOSED → SUPPORTED / REFUTED / UNKNOWN / SUSPENDED
```

### 3.2 类型化答案（`agq/types.py`）

```python
@dataclass
class TypedAnswer:
    analysis_type: AnalysisType  # DESCRIPTIVE / DIAGNOSTIC / PREDICTIVE / PRESCRIPTIVE
    conclusion: Any              # a_τ：聚合值/差异/解释/预测值/方案
    evidence: list               # E：事实、聚合轨迹、支持实例、反例、回测结果
    process: list                # C：规则基元链 + 算子执行记录（可重放）
    confidence: Confidence       # ℓ：REPRODUCIBLE / CONTRIBUTORY / ASSOCIATIVE / INSUFFICIENT
```

关键原则（论文 2.5.1）：**Syn 只组织已验证的结论，表述强度不得超过
证据支持的可信等级**——只有关联证据时说"相关"，不说"导致"。

### 3.3 X→Y 的已知/未知配置（五类查询的分派依据）

GAR ϕ = Q[x̄](X → Y) 中，哪一边已知、哪一边未知，决定该子目标走哪条通道：

| 类型 | X（前提/自变量） | Y（目标/因变量） | 通道 |
|---|---|---|---|
| 事实 | 已知 | 已知——**答案即图元素本身**（实体/关系/属性） | 图直查（fact_lookup），无任何计算 |
| 描述 | **已知**：实体+指标+时期的完整绑定 | 形式已知，值待算 | Ret→Ver 查表（Y 是 X 的确定函数，无假设搜索） |
| 诊断 | **未知**：待假设的原因集 | **已知**：待解释的现象 | 先 Ver 确认 Y 成立，再 Ind 搜 X |
| 预测 | **已知**：历史特征/规律 | **未知**：未来值 | 算法推 Y；验证 = 回测（非 support/confidence） |
| 处方 | **已知**：当前状态+约束，另需**行动集 A** | 目标形态已知 | 在 A 上搜 argmax P(Y\|do(a),X) |

两个推论：
- 描述型的全部风险在**绑定精度**（指标名/年份/量纲/多簇），护栏集中于此；
- 诊断型内嵌一个描述型子问题：**Y 未经数据确认前不得进 Ind**（否则在
  解释幻影）。

### 3.4 子问题分解与依赖波次（Plan 的 X/Y 槽位分析）

**职责划分**：Int 只做规范化（意图对齐 + 符号接地：分析类型、对象、
指标、时间窗、约束），不拆分；融合疑问句（"What was the dollar
increase ..., and how does this growth relate to ..."）在 **Plan 阶段**
被拆成**带依赖关系的子问题 DAG**（`plan_result["subquestions"]`）：

```json
[{"id": 1, "text": "What was the dollar increase in APJC revenue 2023→2024?",
  "role": "comparison",
  "x": ["APJC revenue 2023", "APJC revenue 2024"],
  "y": "dollar increase of APJC revenue 2023→2024",
  "depends_on": []},
 {"id": 2, "text": "how does this growth relate to Robbins' responsibilities?",
  "role": "diagnostic",
  "x": ["APJC revenue growth (Y of subq 1)", "Robbins' responsibilities"],
  "y": "how the growth relates to Robbins' responsibilities",
  "depends_on": [1]}]
```

- **拆分策略**：多个独立疑问词/并列问句才拆；"As Robbins serves as CEO…"
  这类落地从句**不拆**，留在所属子问题的 x 或 constraints 里；
- **X/Y 槽位按角色确定**：comparison/descriptive 的 X 是待检索的事实绑定
  （X₁=2023 值、X₂=2024 值）、Y 是派生趋势；diagnostic 的 Y 是已知现象、
  X 是待假设的驱动因素；factual 的答案即图元素本身……（§3.3 同一张表）；
- **depends_on 的语义**：B.depends_on=[A] ⟺ A 的 Y 是 B 的 X 的一部分。
  无依赖的子问题相互独立，同一波次内并行分析；有依赖的在**上游结论
  落地之后**才执行（controller 的 `_dep_waves` Kahn 分层）；
- **结论注入**：上游子问题验证通过的结论被压缩成事实文本
  （`_derived_fact`：compare → "2023=…, 2024=…, diff=… (verified)"；
  lookup/ratio/fact 同理；关联规则 → premise + verified），注入下游的
  Ret（检索查询增强，"this growth" 回指能看到具体数值）与 Ind
  （`context_facts` 段落：ground truth，假设要解释/关联它们，
  不得重新推导）。

## 4. 统一计算流程（`agq/controller.py`）

```
Ctrl_B[Int → Plan → {Ret ∪ (Ind → Ver)}* → Syn]
```

| 操作 | 模块 | 本项目落地 |
|---|---|---|
| Int | `planner.py` | **规范化（仅）**：LLM + 数据边界（年份/ticker 范围，来自 `kg/schema.py` 的 GraphMeta）——意图对齐（analysis_type/Y）+ 符号接地（objects/tickers/时间窗/约束），不拆分 |
| Plan | `planner.py` | **子问题拆分**（X/Y 槽位 + depends_on，见 §3.4）+ 子目标分解：type（retrievable/derivable）+ kind（anchor/numeric_lookup/comparison/association），association 再分 scope（existential 单点事实 / general 泛化规则）；数值目标附 metric_keywords/year（**逐字抄自指标词表** `metrics/glossary.py`，按问题相关性过滤注入）；KG schema 摘要（节点标签 + motif 榜）同步注入 |
| Ptr | `pointer.py` | **X/Y 查询指针**（Plan 之后、执行之前，按子问题一次，**纯数据探查无 LLM**）：X/Y 短语 → 锚点存在性 + 话题关键词 + 年份→来源文件约束（GraphMeta 边界校验）+ 锚邻边真实话题节点/候选关系 + 指标表真实指标名（行数/年份覆盖）+ 存储路由裁决（graph/metrics/chunks）；产物进 console [Ptr]、trace plan.subquestions[i].pointers（前端）、Ind 的 QUERY POINTERS 段（gar_form §4b：常量只能取自指针/GROUNDING） |
| Ret | 复用现有 | chunk 向量检索（**按子目标文本调用**；**公司词面后缀**——查询无公司名时 ticker 后缀进查询，防跨公司模板区饥饿；**问句目标改用所属子问题的 X/Y 名词短语检索**，`_xy_facts`）+ **词法锁定扫描**（`lexical_scan`：短语组 AND 全量扫公司 chunk，数值/专名锚点用，向量 top-k 的互补通道）+ CSR 图遍历 + 边属性（事实证据） |
| Ind | `constructor.py` | LLM 围绕 Y 提出候选 X（先验引导 = 实体邻边 hints + 全图 motif 菜单 + **meta graph 类型路径菜单**：锚定类型对之间真实存在的 1-hop 关系 / 2-hop 链 / 死胡同，来自 `outputs/graph_schema.json` 全量 motif 索引，`GraphMeta.type_path_menu` 路由 + **实例接地 GROUNDING**：话题词→锚实体邻边真实节点名，无节点话题显式标注走 chunk 载体，`_topic_grounding`），封装为规则基元；支持单关系模式与**多边 motif**（带变量路径，如 subject_to→req→negatively_impacts）；`target_type`/`dst_type` 可缩窄证据范围 |
| Ver | `verifier.py` + `operators.py` | 基元编译为图查询 + 算子计算；**motif 连接匹配**（多变量路径 join，实例跨边拼接取证，**per-hop 匹配统计**精确定位死因：绑定零/hop0 话题零/hopN 话题零=目标无节点/中间跳结构零=schema 死胡同）；**三道关**：①规则审判（support/confidence 阈值 + 反例，reject 即弃）②存在性筛选（实例按相关性排序取 top-k 作证）③**证据语义审计**（`_audit_expressed`：词法打标只数词不读意，SUPPORTED 规则的 top-3 证据由 LLM 复核是否真表达断言，明确判否降 UNKNOWN，审计器故障不拦截）；关系名经 GraphMeta 归一化；数值核查：**多簇 LLM 消歧** + 五道护栏：**metric-goal 一致性**（keywords 与目标现象零内容词重合则拒绑，治答非所问）/ strong / scale / narrative / **evidence context**；图外兜底三通道：**C 通道**（数值：词法锁定+金额抽取+LLM 仲裁，0.8 档）、**B 通道**（机制：共现 chunk+LLM 机制判定，0.5 档 interpretive）与 **B2 通道**（跨 chunk 推断桥：单段无显式机制时，X/Y 双侧各自词法锁定独立证据 + LLM 判定能否搭有依据的影响链，桥显式标推断，0.4 档，LLM 可拒搭）；证据摘录一律**关键词锚定窗口**（`_anchor_window`，锚词覆盖最多者居中，替代头截断——chunk 中部决定性内容不再被切掉） |
| Syn | `synthesizer.py` | 仅用 SUPPORTED 基元**按子目标分组**组织答案；规则（按可信等级陈述）+ 最相关实例引文（chunk 原文 + 出处）共同进 prompt；**证据池复用**：Ret 在各子目标检索的事实（跨目标去重）作为 UNVERIFIED 上下文一并进 prompt——**Syn 不重新检索**，开放型/关系型部分的 interpretive 组装（"falls within the scope of" 级措辞）从池中取料；**三级回答协议**（验证是信任分级不是输出闸门）：每子目标节打标签 [VERIFIED]（按等级陈述）/ [UNVERIFIED — retrieval-based]（必须基于检索上下文给信息性回答，标签明示非验证）/ [NO EVIDENCE]（两者皆无才拒绝）；**输出结构契约**：正文（逐子目标小节）+ 固定 `## SUMMARY` 收尾段（2-4 句直接回答，每部分标 verified/retrieval-based，machine-read），`split_summary` 切分为 trace 的 `answer_body`/`answer_summary`（`answer_text` 全文保留），前端总结高亮 + 正文折叠 |
| Ctrl_B | `controller.py` | **按子目标三路分派**：anchor 只做实体/时期绑定不进管线（**正名规则**：与任一子问题 X/Y 槽位内容词重叠 ≥0.5 的"anchor"实为待求内容，确定性降级为 existential 走检索）；数值目标直达 Ver（跳过 Ind）；existential 关联进 Ret + **存在性核验**（LLM 对引文做直接确认，一条即成立，否则 UNKNOWN）；general 关联进 Ind→Ver；`action_search` 进处方型行动集搜索；`forecast` 进回测外推；`fact_lookup` 进图元素直查；预算 + 终止 |

### 事实型通道（fact_lookup）

答案即图谱中已有的实体/关系/属性，无计算：find_node → 邻边过滤
（relationship + target_hint）→ 命中即 SUPPORTED，答案 = 匹配边
(src, rel, dst) + 属性（ticker/year/出处），REPRODUCIBLE 级。
与 existential 的分工：fact_lookup 返回**图元素**（who/what/which），
existential 核验**一个陈述**（yes/no）。

### 预测型通道（`agq/forecast.py`）

Y 未发生，验证对象是**方法**不是值：

- 三个透明方法（naive / drift / linear），滚动原点回测（**时间隔离**：
  原点 t 只用 <t 的数据），median APE 最小者出预测；
- 成立条件：回测窗口 ≥3 且 median APE ≤ 25%；
- 可信等级封顶 CONTRIBUTORY（历史准≠未来准）；Syn 必须把预测值连同
  backtest 误差区间一起陈述。

### 处方型通道（`agq/actions.py`）

行动集 A 无干预实验数据，用行动的历史披露做观测性估计：

- **行动事件表**（`scripts/build_action_events.py` → `outputs/indexes/
  action_events.parquet`）：全量 KG 中"公司作为主体的动作"关系
  （reduces/invests_in/acquires/repays/terminates……34.8 万事件）；
  bare increase/decrease 是业绩披露（结果）而非杠杆，已剔除；
- **效应**：行动年 t → Y 在 t+1 的相对变化（行动先于业绩，保方向）；
  因果强度 = **秩效应 rank-biserial**（有界 [−1,1]，免疫 loss 类指标
  符号翻转/基期伪影）；support 计**不同公司数**；
- **成立条件**：|effect| ≥ 0.2 且处理组 ≥60% 样本优于对照中位数；
- **可信等级封顶 CONTRIBUTORY**（无随机化/混杂控制，永不授 CAUSAL），
  Syn 以"候选行动 + 历史关联"措辞，禁止承诺因果。

### 迭代闭环（诊断类示例）

```
Q: "Q3 活跃用户稳定，收入为何下降 12%？"
Int  → 分析目标 Y=收入下降，时间窗=Q3，对象=全渠道
Plan → [核实收入下降(Ret)], [构造解释(Ind→Ver)*]
Ret  → 聚合计算：收入确实下降 12%（描述性结论，可复现）
Ind  → 候选1: 渠道A转化率下降 | 候选2: 高价值用户占比下降 | 候选3: 客单价下降
Ver  → 候选1: SUPPORTED(贡献性)  候选2: REFUTED(关键反例)  候选3: UNKNOWN(证据不足)
反馈 → 候选1 继续追查其非事实前提（递归扩展）或终止（预算耗尽）
Syn  → "收入下降与渠道A转化率下降相关，指标分解显示其解释部分降幅（贡献性解释）"
        —— 不说"导致"，因为只有关联+贡献证据，没有因果核查
```

## 5. 与现有代码的关系

```
src/graphrag/
├── agq/                    # 新增：AGQ 框架
│   ├── types.py            #   AnalysisType / Confidence / TypedAnswer / CandidateStatus
│   ├── primitive.py        #   RulePrimitive（分析规则基元）+ Motif（一等对象：
│   │                       #     规则"型" + 匹配实例"例" 的绑定体）+ 形式层 helper
│   │                       #     （declarative_core / claim_x_predicates：ψ 求值
│   │                       #      查询的最小 X，问句原文永远不是合法前提）
│   ├── operators.py        #   分析算子（聚合/比较/相关/贡献…）
│   ├── planner.py          #   Int + Plan
│   ├── pointer.py          #   Ptr：X/Y 查询指针（短语→锚点/节点/关系/指标/年份
│   │                       #     约束/存储路由，纯数据探查；日志+trace+Ind 三处消费）
│   ├── constructor.py      #   Ind：候选基元构造（形式定义注入 skills/gar_form.md）
│   ├── rulestore.py        #   规则资产库：验证过的 GAR = 企业数字 AI 资产
│   │                       #     （正资产注入 Ind 先验，负资产剔除死路候选；
│   │                       #      指纹合并记成色 n_verified，kg_version 降权）
│   ├── skills/             #   LLM skill packs：gar_form.md（规则形式权威：
│   │                       #     literal 五形态 / φ·ψ 两形 / X 合法性清单）+
│   │                       #     financial_analyst.md（机制链模板 + 财报短语手册）
│   ├── verifier.py         #   Ver：图上核查 + 指标数值核查 + 行动集效应估计 + 三值判定 + 修正约束
│   ├── actions.py          #   ActionSetBuilder：处方型行动集搜索（秩效应估计）
│   ├── forecast.py         #   预测方法 + 滚动回测（时间隔离，median APE 门槛）
│   ├── synthesizer.py      #   Syn：答案综合
│   └── controller.py       #   Ctrl_B：主循环 + 预算控制
├── metrics/                # 新增：指标抽取层（数值算子的结构化入参来源）
│   ├── extractor.py        #   规则版抽取（正文 + 表格双路径，含量级/年份归属）
│   └── store.py            #   MetricStore：query / value_for / compare_years / ratio_of
├── kg/                     # 复用：CSR 图存储（Ver 的图查询执行层）
├── indexing/               # 复用：chunk 向量索引（Ret 的文本检索层）
├── retrieval/              # 复用：GraphSearcher（图扩展原语）
└── generation/             # 复用：LLMClient（Int/Plan/Ind/Syn 的模型调用）
```

### 指标数值核查的诚信护栏

规则版抽取存在系统性噪声（OCR 断词、无量级声明的表格、非货币大数），
Ver 只允许同时满足以下条件的数值结论进入 SUPPORTED（对应 REPRODUCIBLE 级）：

1. **重复性**：同一 (ticker, 指标, 年份) 的值在多处独立出现（≥2 次）；
2. **量级一致**：跨年/分子分母之间无 >100× 的可疑量级差；
3. **叙述交叉验证**：表格路径的胜出值能在正文叙述路径找到 ±2% 同值数字。

任一不满足 → UNKNOWN（诚实缺失），错误数值不进入答案。
详见 `docs/development_log.md` 2026-08-13 节。

## 6. 实施路径（由简到难）

1. **描述类（DESCRIPTIVE）**：聚合/比较/趋势 —— 算子简单，先行打通全链路 ✅
2. **诊断类（DIAGNOSTIC）**：候选构造 + 支持度/置信度核查 + 反例提取 —— 体现闭环价值 ✅
3. **预测类（PREDICTIVE）**：历史回测 + 时间隔离 —— ✅（backtest 算子，见 4 节预测型通道）
4. **处方类（PRESCRIPTIVE）**：行动集搜索 argmax P(Y|do(a),X) —— ✅（秩效应估计，见 4 节处方型通道）

当前里程碑：在 FinReflectKG-MultiHopQA 上，用 AGQ 框架跑通描述+诊断类
问题的端到端流程，输出 (a_τ, E, C, ℓ) 四元组答案。
