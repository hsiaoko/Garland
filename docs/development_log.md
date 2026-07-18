# 开发日志

按时间顺序记录每个功能的实现和关键决策。

## 2024-07-16：搭建项目骨架

- 创建项目目录结构：`src/graphrag/`、`scripts/`、`config/`、`docs/` 等。
- 添加 `pyproject.toml`、`requirements.txt`、`.gitignore`。
- 设计模块划分：数据层、KG 层、索引层、检索层、生成层、pipeline、评估。

## 2024-07-16：确定 GraphRAG 检索策略

- 选择**向量 + 图混合**检索路线：
  - 先用语义向量召回相关三元组作为种子；
  - 再在图上做多跳扩展；
  - 最后融合为生成上下文。
- 保留 FAISS 用于向量索引。

## 2024-07-16：引入 MatrixGraph 后端

- 设计 `GraphBackend` 抽象接口。
- 规划两种后端：
  - `NetworkXBackend`：本地验证；
  - `MatrixGraphBackend`：内部 CSR + 外部 GPU 加速。
- 阅读 MatrixGraph 源码，确认其 `ImmutableCSR` 和 `Attributes` 格式。

## 2024-07-16：实现 ImmutableCSR + Attributes

- 实现 `src/graphrag/kg/formats/immutable_csr.py`：
  - 从 edge list 构建 CSR；
  - 出边/入边遍历；
  - 全局/局部 ID 映射；
  - 读写 MatrixGraph 二进制格式。
- 实现 `src/graphrag/kg/formats/attributes.py`：
  - 标量属性：string、int、float、bool；
  - 列表属性：StringList、IntList；
  - `to_matrixgraph_format()` 输出列式描述。
- 实现 `src/graphrag/kg/converters/dataframe_converter.py`：
  - 把 parquet 三元组 DataFrame 转为 CSR + Attributes；
  - 对 `(entity, target)` 去重，生成简单有向图投影；
  - 用 `outgoing_edge_input_order` 对齐边属性。

## 2024-07-16：实现数据加载层

- 实现 `src/graphrag/utils/config.py`：
  - YAML 配置加载；
  - 点号路径访问嵌套配置；
  - 相对路径解析为绝对路径。
- 实现 `src/graphrag/data/kg_loader.py`：
  - `iter_parquet_files()`；
  - `load_kg_sample()` 支持按文件采样和过滤；
  - `get_relationship_stats()`。
- 实现 `src/graphrag/data/qa_loader.py`：
  - QA JSON 加载；
  - 按 hop_count 过滤；
  - 提取 gold path。
- 实现 `scripts/inspect_data.py`：
  - 命令行查看 KG 和 QA 样例。

## 2024-07-16：实现 NetworkXBackend 和 KGStore

- 实现 `src/graphrag/kg/backends/networkx_backend.py`：
  - 基于 `networkx.MultiDiGraph` 实现 `GraphBackend` 接口；
  - 支持动态加三元组、邻居查询、多跳遍历、BFS、PageRank、WCC、子图模式匹配；
  - 支持 pickle 保存/加载和 edgelist/GEXF 导出。
- 实现 `src/graphrag/kg/store.py`：
  - `KGStore` 作为统一入口，委托给底层 backend。
- 实现 `src/graphrag/kg/builder.py`：
  - `build_kg_from_df()` 把 DataFrame 三元组写入 `KGStore`。

## 2024-07-16：实现向量索引层

- 实现 `src/graphrag/indexing/embedder.py`：
  - 基于 `sentence-transformers` 封装文本嵌入；
  - 默认模型 `all-MiniLM-L6-v2`，输出 384 维向量；
  - 支持指定 `device`（`cpu` / `cuda` / `cuda:0`）。
- 实现 `src/graphrag/indexing/vector_index.py`：
  - 基于 FAISS 的向量索引；
  - 支持 `use_gpu` 参数自动切换 GPU/CPU；
  - 支持添加、检索、保存、加载；
  - 保存时自动把 GPU index 迁回 CPU。
- 更新 `config/default.yaml`：
  - 增加 `indexing.use_gpu` 和 `indexing.gpu_id` 配置。

## 2024-07-16：实现检索层

- 实现 `src/graphrag/retrieval/semantic_search.py`：
  - `SemanticSearcher`：把问题编码为向量，调用 `VectorIndex` 召回 top-k 三元组。
- 实现 `src/graphrag/retrieval/graph_search.py`：
  - `GraphSearcher.expand_from_entities()`：从种子实体出发，用 `KGStore.multi_hop_neighbors()` 做多跳扩展；
  - `GraphSearcher.find_entity_by_name()`：支持大小写/空格差异的实体查找。
- 实现 `src/graphrag/retrieval/rag_retriever.py`：
  - `RAGRetriever.retrieve()`：融合语义召回和图扩展，输出最终上下文；
  - 用 `_normalize_triplet()` 统一字段名（`relationship` → `relation`）；
  - 用 `_deduplicate_and_rank()` 去重并限制上下文长度。

## 2024-07-16：实现生成层

- 实现 `src/graphrag/generation/llm_client.py`：
  - 基于 `openai` 库的 LLM 客户端；
  - 兼容 OpenAI 官方 API 和本地/第三方兼容服务（vLLM、Ollama 等）；
  - 支持 `api_base`、`api_key`、`temperature`、`max_tokens` 配置。
- 实现 `src/graphrag/generation/prompt_builder.py`：
  - 把检索到的三元组格式化为 prompt；
  - 包含实体、关系、目标、证据文本和来源元数据；
  - 输出可直接送入 LLM 的消息列表。

## 2024-07-16：实现 Pipeline

- 实现 `src/graphrag/pipeline/index_pipeline.py`：
  - 按配置采样加载 KG parquet；
  - 构建 `KGStore` 并保存；
  - 对 `chunk_text` 生成向量并保存 FAISS 索引。
- 实现 `src/graphrag/pipeline/query_pipeline.py`：
  - `run_query_pipeline()`：检索 → 构建 prompt → 调用 LLM → 返回结果；
  - `run_batch_query_pipeline()`：批量查询。
- 用小样本验证 `index_pipeline` 能正确保存图和索引；
- 用 mock LLM 验证 `query_pipeline` 能端到端返回结果。

## 2024-07-16：实现评估层和 Scripts

- 实现 `src/graphrag/evaluation/metrics.py`：
  - `normalize_answer()`：小写、去标点、去冠词、合并空格；
  - `exact_match()`：归一化后完全匹配；
  - `f1_score()`：token-level F1；
  - `evaluate_predictions()`：计算整体 EM 和 F1。
- 完善 `scripts/build_index.py`：
  - 调用 `run_index_pipeline()` 构建图和向量索引。
- 完善 `scripts/run_qa.py`：
  - 加载 KGStore、向量索引、检索器、PromptBuilder、LLMClient；
  - 批量运行 QA 并保存 predictions；
  - 需要配置 LLM API 才能运行。
- 完善 `scripts/evaluate.py`：
  - 读取 predictions JSON，调用 `evaluate_predictions()` 输出指标。

## 2024-07-16：配置加载支持环境变量

- 增强 `src/graphrag/utils/config.py`：
  - `load_config()` 加载 YAML 后统一展开 `${VAR}` / `${VAR:-default}` 环境变量；
  - API key 等敏感值可通过环境变量注入，避免硬编码。

## 2024-07-16：跑通真实 LLM 的 QA

- 清理 `scripts/run_qa.py`：移除顶部硬编码的 API key 调试代码，改为完全从配置读取 LLM 参数。
- 调整 `config/default.yaml` 中 `generation.api_base` 为实际可用的代理地址（`http://tokenapi.grandhoo.com:3000/v1`）。
- 运行 `PYTHONPATH=src python scripts/run_qa.py --limit 1`：
  - 成功加载 KGStore、FAISS 索引和 QA 数据；
  - 成功调用 DeepSeek 模型并返回答案；
  - 结果写入 `outputs/predictions.json`。
- 发现的问题：当前索引是按 `kg_rows_per_file: 5000` 采样的子图，第一个问题（关于 Cisco）检索到的上下文全是 LLY/KMI，导致答案无法命中。这是检索覆盖度问题，需要在后续通过扩大采样/全量建图或改进检索策略解决。

## 2024-07-16：重构为单一 CSR/Attributes 后端

- 新增 `src/graphrag/kg/backends/csr_backend.py`：
  - 基于 `ImmutableCSR` + `Attributes` 的纯 Python 后端；
  - 实现 `add_triplet` 缓冲、`finalize` 构建 CSR、邻居查询、多跳遍历、BFS、PageRank、WCC、模式匹配；
  - `save` / `load` 用 pickle 持久化 CSR、Attributes 和 ID 映射。
- 扩展 `GraphBackend` 接口：
  - 新增 `has_node`、`find_node`、`get_edge_metadata`。
- `KGStore` 默认后端改为 `CSRBackend`，并暴露 `finalize`、节点/边查询方法。
- 重构 `GraphSearcher`：
  - 移除对 `backend.graph` 的直接访问；
  - 改用 `store.find_node` 和 `store.get_edge_metadata`。
- 更新 `index_pipeline.py`：
  - 显式调用 `store.finalize()`；
  - FAISS metadata 去掉 `chunk_text`，只保留定位信息。
- 更新 `RAGRetriever`：
  - 语义召回后从图边属性补全 `chunk_text` 和来源字段。
- 删除 `src/graphrag/kg/backends/networkx_backend.py`；
- 从 `requirements.txt` 和 `pyproject.toml` 移除 `networkx`；
- `config/default.yaml` 中 `kg.backend` 改为 `"csr"`，`kg.graph_path` 改为 `outputs/kg_graph_csr.pkl`；
- 更新 `docs/backends.md`、`docs/architecture.md`、`README.md`。

## 2024-07-16：简化为单一配置文件

- 用户决定只保留一个配置文件，由用户自己管理是否上传 Git；
- 删除 `config/local.yaml` 和 `config/local.yaml.example`；
- 把原来 `local.yaml` 中的 `generation.api_base` 和 `sampling.kg_rows_per_file` 直接写入 `config/default.yaml`；
- 简化 `src/graphrag/utils/config.py`：移除 `local.yaml` 深度合并逻辑，只加载指定的 YAML 并展开环境变量；
- 更新 `.gitignore` 和文档，移除 `local.yaml` 相关说明。

## 2024-07-16：增加 QA / 索引流程的耗时日志

- `scripts/run_qa.py`：为图加载、模型初始化、向量索引加载、检索器构建、LLM 初始化、QA 数据加载、查询流水线、结果保存等步骤添加 `[QA]` 耗时日志。
- `src/graphrag/pipeline/query_pipeline.py`：为每个问题的检索、prompt 构建、LLM 调用添加单步耗时日志。
- `src/graphrag/pipeline/index_pipeline.py`：为 parquet 加载、图构建、图保存、模型初始化、文本编码、索引保存添加 `[IndexPipeline]` 耗时日志。

## 2024-07-16：添加图扩展调试脚本

- 新增 `scripts/debug_graph_expansion.py`：
  - 加载 CSR 图和 FAISS 向量索引；
  - 打印向量召回的 top-k 三元组；
  - 打印提取的种子实体；
  - 打印图扩展得到的多跳三元组；
  - 结果同时保存到 `outputs/debug_graph_expansion.json`。

## 2024-07-16：给 context 三元组标记来源

- `src/graphrag/retrieval/rag_retriever.py`：
  - 语义召回的三元组标记 `source: "vector"`；
  - 图扩展的三元组标记 `source: "graph"`；
  - 去重时若同一三元组同时来自两者，标记为 `source: "vector+graph"`。
- `src/graphrag/generation/prompt_builder.py`：在 prompt 元数据里显示 `src=vector/graph`。
- `outputs/predictions.json` 的 `context` 字段现在可以直接看到每条三元组的来源。

## 2024-07-17：真正接入 MatrixGraph GPU 图计算

- 新增 `src/graphrag/kg/matrixgraph_runner.py`：
  - 定位 `third_party/MatrixGraph/bin/graphrag_*_exec`；
  - `export_csr()` 把 `ImmutableCSR` 写成 MatrixGraph 可读目录；
  - `run_wcc()` / `run_pagerank()` 子进程调用 GPU 二进制并读回 NumPy 数组；
  - `run_bfs()` 子进程调用 GPU BFS 二进制并读回 NumPy 数组。
- 重写 `src/graphrag/kg/backends/matrixgraph_backend.py`：
  - 继承 `CSRBackend`；
  - `wcc()` / `pagerank()` / `bfs()` 优先调用 MatrixGraph，失败/未编译时回退 Python；
  - `export_for_external(fmt="matrixgraph")` 直接导出 MatrixGraph CSR。
- 新增脚本：
  - `scripts/build_matrixgraph.py`：一键编译 MatrixGraph + GraphRAG wrapper apps；
  - `scripts/export_to_matrixgraph.py`：把 pickle/CSR 目录导出为 MatrixGraph 格式；
  - `scripts/run_matrixgraph_wcc.py`：运行 GPU WCC；
  - `scripts/run_matrixgraph_pagerank.py`：运行 GPU PageRank；
  - `scripts/run_matrixgraph_bfs.py`：运行 Python BFS（保持接口一致）。
- 修复 MatrixGraph 原 app / 内核中的若干 bug（在 third_party 源码中）：
  - `apps/graphrag_wcc.cpp` / `apps/graphrag_bfs.cpp` / `apps/graphrag_pagerank.cpp`：新增 wrapper app，把算法结果写回二进制文件；
  - `core/task/gpu_task/kernel/kernel_wcc.cu`：修复反向扫循环的下标越界/下溢；同时增加沿入边的传播，使 WCC 在有向图上也能正确计算弱连通分量（修复前仅沿出边，会把大量 sink 节点误判为孤立分量）；
  - `core/task/gpu_task/kernel/kernel_pagerank.cu`：移除死代码越界循环；
  - `core/task/gpu_task/kernel/kernel_bfs.cu`：修复 BFS 内核中 `in_visited` bitmap 语义错误（原始代码把顶点 ID bitmap 当成 active 数组下标 bitmap 使用，导致 BFS 在第 0 层后停止；修复后移除该多余检查，BFS 可正确跑多层）。
- 更新 `src/graphrag/kg/store.py`：新增 `create_backend_from_config()` 工厂函数。
- 更新 `src/graphrag/pipeline/index_pipeline.py` 和 `scripts/run_qa.py`：按 `kg.backend` 构造对应后端。
- 更新 `config/default.yaml`：完善 `kg.backend` / `matrixgraph_*` 配置说明。
- 更新 `docs/backends.md` 与 `docs/development_log.md`。
- 验证：
  - 52,677 节点 / 80,240 边子图：WCC 163 个弱连通分量（与 Python CSR 一致），PageRank 12 次迭代收敛；
  - `scripts/run_matrixgraph_wcc.py` 和 `scripts/run_matrixgraph_pagerank.py` 可正常输出 JSON。

## 2024-07-17：定义 MatrixGraph 输入输出并新增 expand 算子

- 明确 MatrixGraph 在 GraphRAG 中的数据契约：
  - 输入：`ImmutableCSR` + `Attributes`（边属性与 `outgoing_edges` 按下标对齐）；
  - 输出：算法返回 **边 index** 或 **顶点级数组**，Python 端再反查 `Attributes` 得到完整三元组/上下文。
- 新增 `third_party/MatrixGraph/apps/graphrag_expand.cpp`：
  - 输入 CSR + 种子 local id 文件 + `k` / `max_degree`；
  - CPU 基于 MatrixGraph `ImmutableCSR` 做 k-hop 出边扩展；
  - 输出 `expanded_edges.bin`（CSR 边 index）和 `reached_vertices.bin`。
- 扩展 `src/graphrag/kg/matrixgraph_runner.py`：
  - `run_expand()` / `expand_from_entities()`；
  - 支持把实体名列表转成 local id 后调用 expand。
- 扩展 `src/graphrag/kg/backends/matrixgraph_backend.py`：
  - `expand(entity_names, k, max_degree)` 返回可直接给 LLM 的三元组字典列表；
  - MatrixGraph 不可用时回退到 Python CSR `multi_hop_neighbors()`。
- 新增脚本 `scripts/run_matrixgraph_expand.py`：
  - 输入种子实体名，输出 JSON 三元组（含 `edge_index`、`chunk_text`、来源元数据）。
- 更新 `scripts/build_matrixgraph.py`：把 `graphrag_expand_exec` 加入默认 target。
- 新增 `docs/matrixgraph_io.md`：完整定义 MatrixGraph 输入输出格式与 Python 映射方式。
- 验证：
  - 从 `"net income"` 出发 k=2/max_degree=5 扩展，返回的 `edge_index` 能正确映射回 `edge_attributes` 中的 `relationship`、`chunk_text`、`source_file` 等字段。

## 2024-07-17：修复 MatrixGraph BFS 内核

- 根因：`core/task/gpu_task/kernel/kernel_bfs.cu` 中 `in_visited` bitmap 语义错位。
  - kernel 用 `in_visited.GetBit(offset)` 判断 active 数组下标是否有效；
  - host 端 swap 后却把按**顶点 ID** 标记的 `out_visited` 赋给了 `in_visited`；
  - 结果第 0 层之后几乎所有 active 顶点都被跳过，BFS 提前终止。
- 修复：删除 kernel 中多余的 `in_visited` 检查，并清理 host 端对应的临时补丁与 bitmap swap/clear 逻辑。
- 同步更新：
  - `src/graphrag/kg/matrixgraph_runner.py`：`run_bfs()` 真正调用 `graphrag_bfs_exec`，Python 端按 `max_depth` 截断；
  - `src/graphrag/kg/backends/matrixgraph_backend.py`：`bfs()` 优先使用 MatrixGraph GPU；
  - `scripts/run_matrixgraph_bfs.py`：更新说明，直接运行 GPU BFS。
- 验证：
  - 链式图 `0->1->2->3->4`：levels `[0,1,2,3,4]`；
  - 分支汇合图：levels `[0,1,1,2,3]`；
  - 带环图：levels `[0,1,2,3]`；
  - 真实 KG（52,677 节点）：从 `'1.25 % senior note due 2024'` 出发，GPU 与 Python CSR BFS 结果完全一致（`max_depth=3` 时到达 733 个顶点）。

## 当前状态

- 图后端已统一为 CSR/Attributes，`chunk_text` 只存一份在 CSR 边属性表中；
- `MatrixGraphBackend` 已接入，WCC/PageRank/BFS/expand 均可调用 MatrixGraph GPU 二进制，失败时回退 Python CSR；
- 配置文件简化为单文件 `config/default.yaml`；
- QA 和索引流程都有详细的耗时日志，便于定位瓶颈；
- 真实 LLM QA 已跑通，但答案质量受限于当前采样子图的覆盖度。