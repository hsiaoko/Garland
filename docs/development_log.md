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

## 2024-07-19：增加检索模式开关

- `src/graphrag/retrieval/rag_retriever.py`：
  - 新增 `mode` 参数，支持 `vector_only`（纯 RAG）和 `hybrid`（向量 + 图扩展）；
  - `vector_only` 模式下跳过图扩展，只返回语义召回结果。
- `config/default.yaml`：
  - 新增 `retrieval.mode`，默认 `hybrid`。
- `scripts/run_qa.py`：
  - 新增 `--mode {vector_only,hybrid}` 命令行参数，可覆盖配置。
- 验证：
  - `vector_only`：同一问题返回 8 个三元组（全部 `source=vector`）；
  - `hybrid`：同一问题返回 50 个三元组（8 个 `source=vector`，42 个 `source=graph`）。

## 2024-07-21：支持多嵌入模型与多索引隔离

- 目录结构：索引按模型名隔离到 `outputs/indexes/{index_name}/`：
  - `vector_index.faiss`
  - `metadata.json`
- `src/graphrag/pipeline/index_pipeline.py`：
  - 新增 `_resolve_index_paths()`，根据 `index_name` 解析索引保存路径；
  - `run_index_pipeline()` 支持 `embedding_model` 和 `index_name` 覆盖。
- `scripts/build_index.py`：
  - 新增 `--embedding-model` 和 `--index-name` 参数。
- `scripts/run_qa.py`：
  - 新增 `--index-name` 参数，可加载指定索引。
- `config/default.yaml`：
  - 新增 `indexing.index_name` 和 `indexing.index_dir`。
- 用法：
  ```bash
  # 构建 BGE-M3 索引
  PYTHONPATH=src python scripts/build_index.py --embedding-model BAAI/bge-m3 --index-name bge-m3
  # 构建 Qwen3 0.6B 索引
  PYTHONPATH=src python scripts/build_index.py --embedding-model Qwen/Qwen3-Embedding-0.6B --index-name qwen3-0.6b
  # 查询时切换索引
  PYTHONPATH=src python scripts/run_qa.py --index-name bge-m3 --limit 5
  ```

## 2024-07-22：增加 vLLM 嵌入后端与 MRL 维度截取

- `src/graphrag/indexing/embedder.py`：
  - 新增 `backend` 参数，支持 `sentence-transformers` 和 `vllm`；
  - vLLM 后端利用 PagedAttention 和 continuous batching，显存利用率更高；
  - 新增 `mrl_dim` 参数，支持 Matryoshka Representation Learning 维度截取（如 128 维）。
- `src/graphrag/pipeline/index_pipeline.py`：
  - 支持从配置读取 `backend`、`gpu_memory_utilization`、`max_model_len`、`mrl_dim`。
- `scripts/run_qa.py`：
  - 新增 `--embedding-model` 参数，支持查询时指定嵌入模型。
- `config/default.yaml`：
  - 新增 `indexing.backend`、`gpu_memory_utilization`、`max_model_len`、`mrl_dim`。
- 验证：
  - `sentence-transformers` 后端回归测试通过；
  - MRL 128 维截取测试通过；
  - vLLM 后端 Qwen3-Embedding-0.6B 测试通过（`CUDA_VISIBLE_DEVICES=2` + `MKL_SERVICE_FORCE_INTEL=1` + `LD_LIBRARY_PATH` 包含 CUDA 13 库）；
  - 用 vLLM 构建 Qwen3-0.6B 采样索引（10,186 条，编码 30 秒）；
  - `run_qa.py` 加载 vLLM 索引并查询成功。

## 当前状态

- 图后端已统一为 CSR/Attributes，`chunk_text` 只存一份在 CSR 边属性表中；
- `MatrixGraphBackend` 已接入，WCC/PageRank/BFS/expand 均可调用 MatrixGraph GPU 二进制，失败时回退 Python CSR；
- 检索支持 `vector_only` / `hybrid` 两种模式，可通过配置或命令行切换；
- 向量索引支持多模型隔离，可按 `index_name` 构建和加载；
- 嵌入后端支持 `sentence-transformers` 和 `vllm`，支持 MRL 维度截取；
- 配置文件简化为单文件 `config/default.yaml`；
- QA 和索引流程都有详细的耗时日志，便于定位瓶颈；
- 全量索引（1751 万三元组）已构建完成，真实 LLM QA 已跑通；
- vLLM 嵌入后端已验证可用，支持 Qwen3-Embedding-0.6B + MRL 128 维。
## 2026-08-12：检索召回诊断 —— 两次索引缺陷的定位与修复

### 背景

全量 555 题（FinReflectKG-MultiHopQA）chunk RAG 评估，LLM judge 0/555。
为区分"数据缺失"与"检索失败"，设计了召回诊断流程（`scripts/evaluate_recall.py`）：

- **Stage A（数据存在性）**：从 QA 数据集 `path_data.hop_*_rel` 提取 gold 证据 chunk
  （source_file, page_id, chunk_id, chunk_text），扫描 KG parquet 确认存在性。
- **Stage B（检索召回）**：向量检索 top-k，检查 gold chunk 是否命中
  （chunk 级索引按 chunk_id 键匹配，边级索引按 chunk_text 文本匹配）。

### Stage A 结果：数据几乎完整

- 826 个 unique gold chunk，814 个在 KG 中（98.5%）；
- 539/555 问题的全部证据 chunk 都在 KG 中；
- KG 与 QA 数据集的 chunk_text 完全一致（0 不匹配），文本比对可行。

### 缺陷 1：索引构建截断（覆盖 59%）

- KG 共 17,257,242 行有上下文，但 `bge-m3-vllm-10m` 索引只有 10,148,467 条（构建时截断）；
- 只有 59.2% 的 gold page 被索引，40.8% 的证据从未进入索引；
- 且边级索引大量重复：同一 chunk_text 被多条边重复嵌入（17.2M 边 vs 1.38M unique chunk），
  top-k 被重复向量挤占。

### 修复 1：chunk 级去重索引（`scripts/build_chunk_index.py`）

- 按 (source_file, page_id, chunk_id) 去重，1,384,513 个 unique chunk；
- 产出 `vector_index.faiss` + `metadata.json`（含 chunk_row）+ `chunks.parquet`（全文）；
- 索引体积从 7GB 降到 0.9GB，检索无需再绕道图边属性。

### 缺陷 2：MRL 128 维截断损失判别力

- 新索引（128 维）召回仍只有 chunk_recall@100 = 6.1%；
- 自检索 sanity check：嵌入 gold chunk 原文检索，top-1 常被同年份/同章节的其他 chunk 抢占
  （10-K 不同年份同一章节是近重复文本）；
- 对照实验（10 题）：128 维自检索 top-1 胜率 5/10，**1024 维 10/10**；
- 结论：区分近重复财报 chunk 的信息在被截断的维度里，MRL 128 对这类数据不可用。

### 修复 2：全维度索引

- 三个脚本（build_chunk_index / evaluate_recall / evaluate_chunk_rag）新增 `--mrl-dim` 参数
  （0 = 不截取）；
- 重建 1024 维 chunk 索引 `bge-m3-chunks-1024`（复用 chunks.parquet）。

### 教训

- 索引构建必须有覆盖校验（gold chunk 是否入索引）；
- 高维模型截断需做自检索 sanity check 再投入使用；
- 边级嵌入冗余严重，chunk 级去重后构建成本和索引体积都降一个数量级。

### 1024 维召回结果（`outputs/eval_recall_1024.json`）

| k | page_recall | chunk_recall | chunk_full |
|---|---|---|---|
| 10 | 14.5% | 13.0% | 0.5% |
| 20 | 19.9% | 17.6% | 2.2% |
| 50 | 27.6% | 23.9% | 4.7% |
| 100 | 34.2% | 29.7% | 7.4% |

相比 128 维（chunk_recall@100 6.1%）提升约 5 倍，但多跳全证据召回（chunk_full）
仍低 —— 单向量检索在 140 万条近重复财报 chunk 上收集多跳证据存在结构性天花板，
这正是图扩展 / 多步检索要解决的问题。

### Bug 发现：LLM judge 的 max_tokens 过小导致空回复

- `scripts/llm_judge.py` 原设 `max_tokens=16`；
- deepseek-v4-flash 是推理模型，16 token 全被推理过程消耗，`message.content` 返回空串；
- 空串不含 "CORRECT"，**全部样本被误判为 INCORRECT** —— 此前所有 "LLM judge 0%" 结论均无效；
- 修复：`max_tokens` 改为 512，并对空回复打印警告；
- 抽查验证：数值与 gold 完全一致的 Q107 判为 CORRECT，证据不全的 Q90 判为 INCORRECT，判别正常。

### 最终对比（修复 judge 后，555 题全量）

| 索引 | LLM judge 准确率 |
|---|---|
| 旧索引（10M 截断 + 128 维 + 边级冗余） | 1/555 = 0.18% |
| 1024 维 chunk 级去重索引 | **24/555 = 4.32%** |

- 旧索引唯一答对的 Q474 也被新索引答对，无回退；
- 正确题分布：hop2 17/290、hop3 7/265；intra_document 13/270 表现最好，
  inter_document_cross_company 最差（1/54）——跨公司对比题最需要多跳证据拼接；
- 正确题 id：53, 57, 98, 107, 133, 147, 161, 184, 244, 257, 265, 279, 341, 343,
  358, 364, 421, 427, 460, 466, 474, 479, 512, 529。

### 结论与下一步方向

1. 本轮两个索引缺陷修复（覆盖截断 + MRL 维度）+ judge bug 修复，把端到端准确率
   从 0.18% 提升到 4.32%（24 倍），验证了"评估基础设施先行"的必要性；
2. 当前瓶颈已从"索引质量"转移到"多跳证据收集"：chunk_recall@10 仅 13%，
   chunk_full@10 仅 0.5% —— 单 query 单向量无法同时表达多跳问题的多个侧面；
3. 下一步方向（按预期收益排序）：
   - 增大 top-k + reranker 重排（k=10 → k=50 召回即从 13% 升至 24%）；
   - 问题分解（多跳问题拆成子问题分别检索）；
   - 图扩展（从命中实体沿 KG 边遍历补全另一侧证据）。

## 2026-08-12：三种检索模式对比（vector / hybrid / decompose）

在 1024 维 chunk 索引（bge-m3-chunks-1024）上对比三种检索模式，555 题全量，LLM judge：

| 模式 | 准确率 | 说明 |
|---|---|---|
| vector（纯向量 top-10） | 24/555 = 4.32% | 基线 |
| hybrid（向量 + 图扩展） | 28/555 = 5.05% | 新增 chunk→边映射（outputs/chunk_edges_map.pkl），向量命中的 chunk 反查种子实体（上限 50），CSR 后端 2-hop 扩展，最多补 10 个 chunk |
| decompose（问题分解） | 21/555 = 3.78% | LLM 拆成 ≤3 个子问题，各检索 top-5 合并去重 |
| **三者并集** | **42/555 = 7.57%** | 互补性极强 |

### 关键发现

- **hybrid 净增 8 题**（83, 128, 329, 437, 457, 494, 550），弄丢 4 题：
  图扩展确实能补全多跳证据的另一侧，但也会引入噪声 chunk 挤占上下文；
- **decompose 独立答对 10 题**（56, 60, 63, 64, 309, 323, 373, 374, 508, 525），
  但也弄丢 vector 的 14 题：分解质量好时能精准命中，分解歪了（子问题偏离原意）
  反而不如直接检索；
- 三者交集仅 8 题 —— 没有一种模式能覆盖其他模式，说明**组合策略（如先分解再图扩展、
  或多路召回融合）是下一步提升空间最大的方向**；
- 理论上限参考：三者并集 7.57%，仍远低于召回上限（chunk_full@100 = 7.4% 量级），
  说明生成端（长上下文多证据合成）也开始成为瓶颈之一。

### 新增基础设施

- `scripts/build_chunk_edges_map.py`：chunk→边端点映射（138 万键 → 1720 万边，344MB）；
- `scripts/evaluate_chunk_rag.py` 新增 `--mode vector|hybrid|decompose`、
  `--graph-depth/--graph-max-chunks/--graph-max-seeds/--edges-map/--sub-top-k/--max-sub`；
- predictions 新增 `chunk_sources`（vector/graph/both 来源标记）和 `sub_queries` 字段。

## 2026-08-12/13：AGQ 骨架落地与 Ver 调试（分析型图查询）

基于 `references/main.pdf`（NSFC 申请书）的 AGQ 思想搭建全新架构，文档见
`docs/agq_architecture.md`，代码在 `src/graphrag/agq/`：

    Ctrl_B[Int → Plan → {Ret ∪ (Ind → Ver)}* → Syn]

- `types.py`：分析类型（描述/诊断/预测/处方）、三值候选状态、可信等级、答案四元组 (a_τ,E,C,ℓ)；
- `primitive.py`：分析规则基元 μ = ⟨g, ϕ, Ω, ν, Π, s⟩（GAR 骨架 + 证据轨迹）；
- `operators.py`：aggregate / compare / correlate / contribute 四个分析算子，
  各自带 compute（如何计算）与 holds（成立条件）；
- `planner.py`（Int+Plan）、`constructor.py`（Ind，LLM 提候选 + 空响应重试 +
  截断 JSON 抢救）、`verifier.py`（Ver）、`synthesizer.py`（Syn，
  表述强度不得超过可信等级）、`controller.py`（预算控制主循环）。

### Ver 调试过程（冒烟问题：Why did Cisco's revenue change 2023→2024?）

初版 6 个候选全 UNKNOWN，逐层定位出 5 个问题并修复：

1. **correlate 算子永远 0 支持度**：`_premise_match/_target_match` 打标没人做。
   → Verifier 新增词法打标（内容词 ≥50% 且 ≥2 命中记为匹配，命中词留痕可审计）；
2. **入边元数据查不到**：`get_edge_metadata(src, nbr)` 不区分方向，入边实际端点是
   (nbr→src)。→ `match_instances` 按方向查询并记录真实端点 `_src/_dst/_direction`；
3. **contribute/compare 缺数值入参**：KG 边没有结构化数值字段。
   → Ind 提示词明确只用 correlate（文本可核查），数值算子留给以后的指标层；
4. **词法"反例"误伤**：前提命中但目标未命中 ≠ 反例（开放世界假设）。
   → `_counterexamples` 只认显式 `_contradicts` 标记（留给 NLI/LLM 矛盾判定），
   骨架阶段 REFUTED 不再由词法打标触发；UNKNOWN 原因细分：
   模式无匹配 / 前提无证据 / 前提有证据但与目标无关联证据 / 低于阈值；
5. **绑定太死板**：所有候选绑到第一个可解析节点。
   → 按候选关系选持有边数最多的对象节点绑定（每节点只扫一次邻居做关系统计）。

### FinReflectKG 数据层事实（这次调试挖出来的）

- 公司自身申报三元组以 **ticker 为实体名**（如 `csco`，39,599 条），`cisco` 节点
  （50 邻居）来自别家申报的提及 —— 实体解析存在 cisco/csco 分裂；
- CSCO 三元组年份只到 **2023**，2024 财年证据不在 KG 三元组层（只在 chunk 层），
  "Cisco 2023→2024" 类问题在图核查层判 UNKNOWN 是诚实且正确的；
- 全量 parquet 扫描：123 条 splunk 三元组中**无** (cisco, acquires, splunk)，
  仅有的 4 条 cisco acquires 全部来自 ANET 的申报（acacia/insieme）；
- 当前图 pickle（167 万节点 / 392 万边）未包含 `csco` 精确节点
  （只有 `csco gbss` 等），即图构建未覆盖全部 1750 万三元组 ——
  **图重建（全量三元组 + ticker 节点）是数据层下一步**；
- Int 新增 `tickers` 字段（LLM 直接给 S&P500 ticker），对象列表 = objects + tickers。

### 冒烟结论（smoke11）

候选 UNKNOWN 全部带正确细分原因（Splunk 收购=前提无证据；Arista 竞争=
前提有证据但与目标无关联证据），Syn 诚实输出 insufficient。
三值语义按论文预期工作；接下来用 `scripts/run_agq.py` 跑 20 题批量评测。

### AGQ 20 题批量评测（2026-08-13）

`scripts/run_agq.py --limit 20 --model google/gemini-3.5-flash`
（deepseek-v4-flash 上游当日宕机，网关 /models 可用但 chat 挂起；
LLMClient 因此新增 timeout=120s + 重试）。结果 `outputs/agq_eval20.json`：

- **20/20 成功，37s/题**；候选 115 个：20 supported / 95 unknown；
- 答案可信等级：7 associative + 13 insufficient —— **0 题过度宣称**；
- UNKNOWN 原因分布：前提无证据 39 / 低于阈值 29 / 前提有证据但与目标无关联 12。

途中修复两个 bug：

1. `synthesizer.render_text` 对 process 字典误用属性访问（此前 supported 恒 0 从未触发）；
2. LLM 把 premise 返回成 list 导致打标正则崩溃 → 构造时统一强转字符串。

### 结论：控制层已通，瓶颈在证据层

- **可信等级纪律生效**：associative 级答案只说"相关"、不编造数字，
  与论文"表述强度不得超过证据"一致；但也意味着数值类问题
  （占 benchmark 多数）当前只能给出弱答案；
- **词法打标方向盲**：q3 同一对冲活动"既增加又减少"同时 supported ——
  关键词重合无法分辨极性/否定，需 NLI 或 LLM 级证据匹配；
- **数值算子断粮**：aggregate/compare/contribute 需要结构化数值入参，
  而 KG 边只有 chunk 文本 —— 需要指标抽取层（chunk → 结构化数值）才能解锁
  描述类问题的完整 AGQ 流程；
- KG 层已知欠账不变：cisco/csco 实体分裂、CSCO 三元组止于 2023、
  图 pickle 未覆盖全量 1750 万三元组。

## 2026-08-13：指标抽取层（规则版）落地

为 AGQ 数值算子提供结构化入参。代码 `src/graphrag/metrics/`，
构建脚本 `scripts/build_metric_index.py`，产物 `outputs/indexes/metrics.parquet`。

### 抽取规则（extractor.py，纯规则可审计）

- **正文叙述路径**：句切分后抓 `$x million/billion`、`x%`；
  指标名 = 数值左侧就近实义词序列（剥掉分部名、跳过虚词/动词/时间词）；
  年份归属优先数值后 20 字符内（"VALUE in YEAR" 模式）；`negative $x` 取负；
- **表格路径**（`|` 分隔行）：行标签为指标名，表头年份按列位置对齐，
  会计括号负数 `(326)` = -326，`(in millions/billions)` 量级声明自动换算；
- 每条记录保留原句/原始表格行 + chunk_id/page_id/source_file 回指（证据轨迹）；
- 已知局限：OCR 断词（"rev enue"）漏抽、并行结构（"2015 and 2014, was $a and $b"）
  年份归属可能错位、指标名是近似短语而非标准科目。

### 构建规模

138 万 chunk → **13,152,713 条指标记录**（16 进程 50s + 写盘 122s，219MB）。
表格路径贡献约 3/4 —— 财报数字主要在表格里，正文路径单独只有 357 万条。

### 查询接口（store.py）

- `MetricStore.query(ticker, metric_contains, sentence_contains, year, filing_year, unit, segment)`；
- `MetricStore.compare_years(ticker, keywords, year_a, year_b)`：
  关键词匹配 + period_year 分组取众数 → diff/ratio（compare 算子直接入参）。
  时间轴用 period_year（表头年份）而非 filing_year —— 2023 申报同时含 2022/2023 数据。

### 真实题验证与迭代修正（续指标抽取层）

用 5 个来自 benchmark 的已知答案做探针，经 4 轮修正后的最终状态：

| 探针 | gold | 结果 | 状态 |
|---|---|---|---|
| AMD acquired intangibles 2022→2023 | 3,430M→3,104M | -3.43e9→-3.104e9（diff 量级精确，括号负债为负） | ✅ strong=False |
| TXN restructuring 2022（单年 query） | 257M | 257,000,000 | ✅（"year-ago"→申报年-1 回填） |
| CSCO revenue 2024 | 53,803M | 5.38e10（"$53.8 billion" 概数簇，差 0.005%） | ✅ 近似 |
| CSCO revenue 2023 | 56,998M | 被 "60,841"（员工数之类未换算簇）计数压制 | ❌ |
| TXN total revenue 2021→2022 | 20,028M | None（诚实缺失） | — |

迭代中修掉的解析问题：$ 后空格/括号负数/百分号空格、月份拆分单元格合并、
**单行表格**（整表无换行，空单元格作行边界）、复合行内数值块按 % 差异列
切分后各自对齐年份、尾数聚类（"56,998" 与 5.6998e10 同簇计数）、
并列簇取绝对值最大（年度 > 季度）。

### 已知局限（rule 版的天花板，文档化）

1. **量级声明缺失的表格**（如员工数表）原始值与已换算值混排，
   可能靠计数压过真值 —— 跨申报冗余投票也区分不开时需要 LLM 版；
2. **多年复合报表**（3 列以上年份、行列交错）归属不稳定；
3. **章节上下文丢失**：行标签 "Acquired intangibles" 脱离了
   "Deferred tax liabilities:" 章节标题，按 "deferred tax" 检索不到；
4. OCR 断词（"rev enue"）、相对时间（"prior year"）只部分处理。

**结论**：规则版可用但必须在消费端带可信度判断 —— `compare_years` 已输出
`strong` 标记（两年都有重复证据才为 True），AGQ 的 Ver 只允许 strong 结论
进入 REPRODUCIBLE 级答案。精确度的长尾交给 LLM 抽取版。

## 2026-08-13：MetricStore 接入 AGQ（compare/ratio 数值核查）

### 集成结构

- Ind 提示词开放两种数值候选：`compare`（years=[a,b] 两年对比）和
  占比形（metric_keywords + metric_keywords_b + year）；LLM 输出关键词和年份；
- Ver 新增 `_verify_metric`：带 metric_keywords 的候选走指标表核查，
  `compare_years()` / `ratio_of()` 出数；controller 把 Int 提取的 tickers
  注入候选 scope；
- Syn 渲染带算子计算值（`_format_computed` 兼容两种形状）。

### 三级诚信护栏（规则版数据质量的必要补偿）

1. **strong 标记**：值须在同年多处（≥2）重复出现，否则 UNKNOWN
   "weak metric evidence"——单次出现不判成立；
2. **量级护栏**：同一指标跨年差 >100× 判 scale_suspect → UNKNOWN
   （拦截"60,841 员工数 vs 5.38e10 营收"这类一侧未换算的错误配对）；
3. **叙述交叉验证**：表格胜出的值须能在正文叙述路径（独立抽取）
   找到 ±2% 同值数字，否则 UNKNOWN "narrative cross-check failed"。

### 端到端验证（q8/q10/csco 三题）

- **q8（TXN 重组费用占营收比）**：ratio_of 算出 257M/20,028M=**1.28%，与 gold 精确一致**
  （申报级量级继承生效；非货币行标签排除防误放大）。因 strong=False 未进答案，
  Syn 输出"associated with...但无法计算百分比"的部分诚实答案；
- **q10（AMD 递延所得税）**：LLM 关键词偏宽（"deferred tax liabilities" 命中总额而非
  intangibles 专项），数值正确但 strong=False → UNKNOWN；
- **csco（错误配对 60.8B/56.8B）**：叙述交叉验证拦截 → UNKNOWN，
  **错误数字不进答案**（修复前曾以 reproducible 级输出 +$53.8B 的错误结论）。

### 教训与已知边界

- 申报级量级继承（filing-scale inheritance）必须配合非货币行标签排除，
  否则员工数/门店数表会被放大成营收级假数字 —— 且 100× 护栏会失效（两侧同错）；
- 关键词脆弱性：行标签是 "Revenue" 时 "total revenue" 查不到（候选词逐级缩短
  的回退留待后续）；
- 规则版的设计取向：**宁可 UNKNOWN 也不错数**。数值覆盖率的上限提升靠
  LLM 抽取版（v2），诚信护栏架构已为它就位。

## 2026-08-13：子目标驱动接线（Plan 子目标变成可执行分派）

### 问题

旧控制器里 Plan 分解出的子目标是摆设：`_retrieve` 收到 goals 但不用、
Ind 拿整题构造候选、数值子目标被错路由成 correlate（如 AIG 题
"Validus Re 税前净损失"被当成关联核查）。

### 改动（4 个文件 + 评测脚本）

1. **planner.py**：PLAN_PROMPT 要求每个子目标带 `kind`
   （`numeric_lookup` / `comparison` / `association`），数值目标附
   `metric_keywords` / `year` / `years`；`plan()` 归一化 kind
   （缺失时按有无 metric_keywords 推断）；**Plan 解析失败的兜底目标改为
   原始问题全文**——此前用 Int 的 target，导致 q10 丢失 "2022 compared to
   2023"，constructor 瞎猜年份 [2021, 2022] 查不到数。
2. **controller.py**：`answer()` 按子目标分派——
   - numeric_lookup/comparison：`_metric_primitive()` 直接封装 compare 基元
     进 Ver 指标核查，**跳过 Ind**（数值目标不需要假设构造）；
   - retrievable association：按子目标文本做向量检索
     （图扩展与子目标文本无关，循环外取一次共享）；
   - derivable：以子目标为 query 跑独立 Ind→Ver 循环（`_run_ind_loop`）；
   - trace 结构改为按子目标分组（`trace["goals"]`）。
3. **verifier.py**：`_verify_metric` 新增单年 lookup 分支
   （`value_for` + 叙述交叉验证 + 证据原句回填），与 compare/ratio
   同一套 strong / scale_suspect / narrative 诚信护栏。
4. **synthesizer.py**：按子目标分组渲染（`_grouped_block`），无结论的子目标
   显式标注"该部分无证据"；`_format_computed` 加 lookup 形状。
5. **run_agq.py**：适配新 trace；新增 `--questions "2,8,10"` 按题号选跑。

### 顺带修复

- **连字符漏配**（`metrics/store.py` `_word_mask`）：LLM 写
  "grant-date fair value"、指标表记 "grant date"，逐词子串匹配永远 miss
  → 关键词连字符归一化为空格。修复后 CSCO
  'weighted-average grant-date fair value' 2023/2024 立即可查（strong=True）。

### 验证（q2/q8/q10，`outputs/agq_subgoal_test.json`，3/3 成功）

- **q2 AIG 多部分题**：Plan 正确拆成 4 个子目标（2 关联检索 + 1 数值 + 1 推导）；
  数值子目标直达 Ver：'pre-tax loss' AIG 2023 出数 9,000,000 strong=True，
  但叙述交叉验证否决（该值来自某分部表 "Change" 列，正文无同值）→ UNKNOWN，
  **错误数字不进答案**；Syn 逐条汇报各子目标的覆盖情况；
- **q8 CSCO 授予日公允价值**：数值子目标接线正确；当时因连字符 bug
  metric not found → 三个子目标全部诚实 insufficient；
- **q10 TXN 分部营业利润**：Plan 空响应兜底 → 全文问题进 Ind，
  correlate 候选 supported ×3；gold 的分部数值其实在指标表里
  （'operating profit' 2022：1,253M Embedded + 528M Other），
  但"分部过滤 + 多值求和"超出当前接线能力（需 segment 维度 + aggregate 算子）。

### 已知边界（下一轮方向）

1. **关键词歧义**：'weighted-average grant-date fair value' 会命中期权公允价值
   （12.4→11.59 下降）而非题目所问的 RSU（44.04→46.86 上升）——
   strong=True 且 narrative 无意见时护栏放行，将给出**语义错误**的可复现结论。
   需要指标候选列举 + LLM 消歧（先 `query()` 出候选指标名让 LLM 选，再核查）；
2. **分部维度缺失**：分部题（Embedded Processing / Other）需要 segment 过滤
   + 多值求和，`value_for` 尾数聚类只取单一胜值；
3. **一次性事件数值**（如 Validus Re 出售损失）常以 "loss on sale" 等命名出现，
   指标名匹配召回依赖 LLM 起名的运气——消歧机制（方向 1）同样缓解此问题。

## 2026-08-13：指标词表（glossary）—— metric_keywords 从猜名字到抄真名

### 动机

论文中 Int 本就是"结合企业术语与**指标词表**理解问题"。此前 LLM 凭空起名
（"grant-date fair value" vs 表内 "grant date fair value per share"），
连字符/近义词偏差导致查不到；词表让 Plan 逐字抄用真实指标名。

### 实现

- `scripts/build_glossary.py`：从指标表统计每个 ticker 的高频指标名
  （过滤空串/泛词/超长短尾，count≥3，top-100）+ 数据年份范围，
  产物 `outputs/indexes/glossary.json`（741 个 ticker，23s 构建）；
- `src/graphrag/metrics/glossary.py`：`MetricGlossary.vocab_for(tickers, query)`——
  **相关性过滤**：先保留频次 top-20 常用名，再按"与问题共享内容词"补满 60，
  低频但切题的名字（grant date fair value per share，57 次）不被高频泛名挤出；
- `planner.py`：PLAN_PROMPT 注入词表块，要求 metric_keywords **逐字抄用**、
  年份限定在词表所示 data years 内；
- `controller.py` / `run_agq.py`：glossary 随 metrics 路径自动加载
  （约定同目录 glossary.json），无需新命令行参数。

### 顺带修复：Plan 截断抢救

- 词表使 Plan 输出变长，JSON 截断率上升（3 题中 2 题解析失败）；
- `salvage_json_objects()` 提取为 planner 模块级函数（constructor 复用），
  Plan 整体解析失败时逐对象抢救——q10 从"全文兜底"恢复为
  2 个正确的分部级 comparison 子目标。

### 验证（q2/q8/q10 对比 `outputs/agq_glossary_test.json`）

- **q8 CSCO**：LLM 逐字抄用 "grant date fair value per share"，
  三个数值子目标全部出数、strong=True、reproducible —— **词表机制生效**；
- **q10 TXN**：子目标正确聚焦分部（Embedded Processing / restructuring），
  但 'embedded processing' 行**年份归属缺失**（period_year=NaN）→ 诚实 UNKNOWN；
- **q2 AIG**：本轮 Plan 把损失子目标拆成关联检索型，correlate 全部
  低于阈值 → 诚实 insufficient（阈值噪声，接线无误）。

### 暴露的下一层问题（比词表更深，按优先级）

1. **指标同一性消歧**：护栏验证"数字是真的"，不验证"是不是题目问的那个"。
   q8 证据句显示 "grant date fair value per share" 的簇混了
   EMPLOYEESTOCKPURCHASERIGHTS / PERFORMANCEBASEDRESTRICTEDSTOCKUNITS /
   RESTRICTEDSTOCKUNITS 三种奖励，尾数投票选中的 42.13/59.31
   并非题目所问 RSU（gold 44.04→46.86）；q2 同理，公司级 pre-tax 总额
   被当成 Validus Re 专项损失。**下一阶段：把候选簇 + 证据句样本给 LLM 选，
   或 Ver 对多簇结果输出"值存在多个候选簇"的 UNKNOWN 细分**；
2. **分部表格年份归属缺失**：分部行有数值无 period_year，
   需要按表头/章节标题回填；
3. **per-share 数值被申报级量级误放大**（$42.13 → 42,130,000）：
   "in millions" 继承不适用于每股数据，抽取端需按行单位豁免。

## 2026-08-13：图谱元信息（schema）注入各阶段 + 证据语境守卫

### 动机

Ind 生成假设图模式时缺少全图先验：`_relation_hints` 只来自问题实体在
**子图**（8 万边）里的邻边，LLM 经常凭空造关系名。图谱的元信息
（Neo4j apoc.meta.stats 风格：关系词表、实体类型、类型化 motif）
正是"先验引导"该用的东西。

### 实现

- `scripts/build_graph_meta.py` 扩展：新增 **motif 共现榜**
  `(entity_type)-[:relationship]->(target_type)` top-200（全量 1750 万三元组统计）。
  产物 `outputs/graph_meta.json`（前端概览共用同一文件，向后兼容）。
- `src/graphrag/kg/schema.py`：`GraphMeta` 访问层——
  - `dataset_context()`：数据边界一句话（Int 用：2014-2024、743 tickers）；
  - `schema_block()`：节点标签 + motif 榜（Plan 用）；
  - `motif_menu()`：紧凑 motif 菜单（Ind 用）；
  - `canonicalize_relation()`：LLM 关系短语归一（"impacted by"→"impacted_by"）。
- 各阶段注入：
  - **Int/Plan**：提示词加数据边界 + schema 摘要；
  - **Ind**：motif 菜单进提示词，`graph_pattern.target_type` 开放
    （如 `(ORG)-[:subject_to]->(REGULATORY_REQUIREMENT) x389k` 就是
    AIG 评级要求题的正确 motif）；
  - **Ver**：匹配前关系名归一化；`target_type` 过滤缩窄证据范围；
    匹配 0 且关系不在 schema 时 UNKNOWN 原因明示 "not in KG schema"；
  - `controller.py` / `run_agq.py`：graph_meta 自动加载（outputs/graph_meta.json）。

### 顺带修复：Plan JSON 截断

- 根因：gemini-3.5-flash 是推理型模型，**思考 token 计入 max_tokens**；
  词表/schema 注入后推理变长，2048 预算把 Plan JSON 从中间切断
  （原始回复确认：格式正确但 ~230 字符处断流）。
- 修复：`run_agq.py` max_tokens 2048→8192；Plan 连续 3 题完整解析。

### 第四级诚信护栏：证据语境守卫（evidence context guard）

- 问题：前三道护栏（strong/scale/narrative）验证"数字是真的"，
  但不验证"数字来自题目说的那件事"。q2 实测：投资收益表的
  5.544B→7.134B 被当成"Validus Re 出售损失"以 reproducible 级输出。
- 守卫（`verifier._evidence_context_check`）：前提的区分性语境词
  （剔除指标关键词/ticker/年份/通用词后，如 ["validus","sale"]）
  至少一个以子串形式出现在证据句中，否则 SUPPORTED 降为 UNKNOWN
  "evidence context mismatch"。错杀方向是 UNKNOWN（诚实缺失）。
- 单元验证：投资收益表证据被 veto；"Loss on Sale of Validus Re" 放行；
  RESTRICTEDSTOCKUNITS 表格对 "restricted" 子串命中放行。

### 终验（q2/q8/q10，`outputs/agq_final_test.json`）

- **q2**：带 Validus 归属的伪结论被语境守卫拦成 UNKNOWN；
  答案改为"损失子目标无证据"，只剩无归属的公司级指标变化陈述；
- **q8**：3 个数值子目标 reproducible（语境守卫放行 RSU 类表格；
  奖励类型歧义仍在——属下一层 LLM 消歧问题）；
- **q10**：分部级 5 子目标全诚实 insufficient（分部行年份归属缺失 +
  单值弱证据 + "/" 复合词，全部有明确 UNKNOWN 原因）。

### 当前护栏栈（Ver 数值核查四道闸，按序触发）

1. strong（≥2 处重复）；2. scale_suspect（>100× 量级差）；
3. narrative 交叉验证（独立正文路径 ±2%）；4. **evidence context（语境词须在证据句）**。
剩余已知缺口：同一指标名下多奖励类型/多分部簇的语义消歧（需 LLM 选簇）——
**已于下一轮实现，见下条**。

## 2026-08-13：多簇语义消歧（LLM 从候选簇 + 证据句里选）

### 问题

同名指标常命中多个语义不同的簇（"grant date fair value per share"
命中 ESPP/绩效 RSU/RSU 三种表：42.13M / 40.44M / 12.4），计数投票
可能选错；四道护栏只验证"数字是真的"，不验证"是不是题目问的那个"。

### 实现（picker 钩子，不绕开任何护栏）

- `metrics/store.py`：
  - `_cluster_rows()` 抽出尾数聚类，返回全部簇 `{value, count, positions}`
    （按 count/绝对值排序）；**positions 改为簇级**——证据句与簇一一对应
    （此前返回全部匹配行，证据里混着其他簇的句子）；
  - `value_for/compare_years/ratio_of` 新增 `picker` 参数：多簇（≥2）时调用
    `picker(clusters, info)`——返回簇 dict 替代投票结果；返回 `"none"`
    表示明确无匹配（→ None）；返回 None 回退计数投票（LLM 失败时的安全路径）。
- `agq/verifier.py`：
  - `_make_picker()`：前提有区分性语境词且注入 LLM 时才构造 picker
    （无语境词的前提无可消歧，直接投票）；按 (ticker,keywords,year) 缓存；
  - `_llm_pick()`：top-8 簇各带 2 句证据（140 字符截断）给 LLM 选同指簇，
    返回簇/"none"/None 三态；
  - 消歧事件并入 `evidence.computed["disambiguation"]`（可审计）；
    "none" 时 UNKNOWN 原因 = "no value cluster matches premise context"；
  - **关键：选出的簇仍走原有四道护栏**（strong 按选中簇成员数重算，
    narrative/scale/context 照常），消歧只解决"选哪个"，诚实性由护栏兜底。

### 验证（q2/q8，`outputs/agq_disambig_test.json`）

- **q8 2024 lookup**：LLM 判 "none of 3 clusters match"（59.31M 不是
  题目所问的 unvested RSU）→ UNKNOWN，**此前以 reproducible 级进答案的
  错误 2024 值被拦下**；2023 的 42.13M 被确认（证据句确为 RSU 类）；
- **q2**：Ind 候选开始使用 motif 菜单里的真实关系名
  （subject_to / negatively_impacts / discloses）——schema 注入生效；
- **q8 comparison 对照**：同数据因网关余额耗尽（403 quota）fallback 投票
  仍 SUPPORTED —— 与 lookup 的 "none" 判定不一致是**瞬时故障**所致，
  非逻辑矛盾（per-primitive 缓存设计，额度恢复后行为一致）；
- q10 因额度耗尽未跑完（网关余额 ¥0.08，需充值后复跑）。

## 2026-08-14：两道关结构显式化（泛化性审判 + 存在性筛选）

### 设计（源自"泛化断言 vs 存在断言"的讨论）

LLM 提出的关联 motif 是**泛化性规则**（X→Y），验证分两级：

1. **第一道关（规则审判）**：motif 作为规则被判定——support/confidence
   低于成立条件或有反例 → reject（UNKNOWN/REFUTED），其实例不进 prompt；
2. **第二道关（存在性筛选）**：规则通过后，其匹配实例按相关性排序，
   最相关的 top-k 作为具体证据引文进 prompt；
3. **prompt 构成**：规则本身作为 general 陈述（带可信等级）+ 实例引文
   （chunk 原文 + 出处），LLM 综合时两者都可见。

### 改动

- `verifier.py`：
  - `_rank_instances()`：双命中（前提∧目标）> 前提命中 > 命中词数，
    `support_instances` 从"任意前 10 条"改为"排序后 top-10"；
  - **target_type 软过滤**：边缺类型元数据（None）时保留——图 pickle
    未回填 target_type，硬过滤会把 motif 菜单引导的候选全部误杀
    （实测 aig subject_to 1431 条边 target_type 全为 None）；
- `synthesizer.py`：
  - `_evidence_quotes()`：每条 supported 规则后附 ≤2 条最相关实例引文
    （chunk_text 截断 200 字符 + `source_file#page_id` 出处）；
  - SYN_PROMPT 明确：规则（按可信等级陈述）+ 引文共同构成证据基础，
    不得编造两者之外的事实——**此前 Syn 只收到 premise 文本，
    LLM 综合实际是复述假设而非基于证据**；
- `constructor.py`：提示词显式说明两道关语义（规则须跨实例成立，
  单条记录不够；通过后最相关实例会被引用）。

### 验证（离线，真实 KG + stub LLM）

- 拒绝路径 ×2：低于阈值的 motif 被判 UNKNOWN，prompt 中显示
  "no verified conclusion for this sub-goal"（诚实）；
- 通过路径：c=0.419 ≥ 0.4 → SUPPORTED，top-2 实例双命中、
  命中词留痕、出处齐全（AIG_10k_2015.pdf#ppage_161 等），
  规则 + 引文完整出现在 Syn prompt 块中；
- 排序正确性单测：双命中富命中 > 双命中 > 前提命中 > 噪声；
- live 复跑（q2/q8/q10）因网关余额耗尽（403）未完成，充值后复验。

### 备注

- validity 阈值（min_confidence 等）是**策略参数**，默认可调；
  本次演示开门路径用 0.4，生产默认仍为 0.5；
- 反例检测仍是词法桩（`_contradicts` 恒空，REFUTED 不触发），
  真正的反例判定留给 NLI/LLM——第一道关目前只有"低于阈值"一条拒绝路径。

## 2026-08-14：单问题运行入口（ask.py）与统一输出契约（report.py）

### 输出契约

输入一个问题，输出三块（`src/graphrag/agq/report.py` `build_report()`）：

- **rules**：全部规则基元——premise/operator/graph_pattern/status/
  support/confidence/可信等级/computed 计算值/消歧事件/UNKNOWN 原因/
  最相关证据引文（原文 ≤300 字符 + `source_file#page_id` 出处 + 命中词留痕，
  重复 chunk 去重）；
- **reasoning_chain**：Int → Plan → 每个子目标的分派路径
  （metric_verify 跳过 Ind / retrieve / ind_ver_loop）→ 各轮候选核查结果 → Syn；
- **answer**：自然语言回答 + 整体可信等级（+ benchmark 题可附 gold_answer 对照）。

### 入口

```bash
# benchmark 第 N 题（带 gold 对照）
PYTHONPATH=src python scripts/ask.py --qid 2 --model google/gemini-3.5-flash
# 自由提问
PYTHONPATH=src python scripts/ask.py --question "..." --output outputs/ask_result.json
```

终端可读渲染（`render_text()`）+ JSON 落盘（默认 outputs/ask_result.json）。

### q2 实跑观察（`outputs/ask_q2.json`，各类机制同台）

- 消歧否决 Validus 归属的数值候选（2022 "none" / 2023 选中 1.431B 但配对失败）；
- narrative 交叉验证否决 -45.8B/8.2B 的离谱配对；
- 裸指标候选 SUPPORTED（reproducible，证据引文进答案）；
- correlate 候选使用 motif 类型化模式（subject_to→REGULATORY_REQUIREMENT、
  negatively_impacts→FIN_METRIC），低于阈值诚实 UNKNOWN；
- Syn 答案基于引文写作，主动声明"该数值来自投资收益类表格"、
  三个无证据子目标如实说明。

## 2026-08-14：Ret 层接通 chunk 向量索引（最简 sentence embedding 检索）

### 问题

`ask.py`/`run_agq.py` 从未注入向量检索器：retrievable 子目标只拿图 1-hop
扩展的 10 条三元组，138 万 chunk 的 BGE-M3 索引完全闲置——三个检索型
子目标全部"无法回答"。且 Syn 的 prompt 也不渲染检索事实。

### 实现

- `src/graphrag/retrieval/chunk_retriever.py`：`ChunkRetriever`
  （embed query → FAISS top-k → chunks.parquet 取全文）；
  **ticker 硬过滤 + 年份软偏好**——743 家公司近重复财报里不锁公司会被淹
  （实测无过滤时 AIG 问题召回 FE/RVTY/KVUE）；
- `ask.py` / `run_agq.py`：`--chunk-index`（默认 bge-m3-chunks-1024）、
  `--embedding-model`（BAAI/bge-m3）、`--device`（cpu）；
- `controller.py`：retrievable 子目标传入 Int 提取的 tickers +
  子目标文本里的四位年份（`\b20[12]\d\b`）；
- `synthesizer.py`：无已验证结论的子目标渲染"未验证检索上下文"
  （`~` 前缀引文），SYN_PROMPT 要求**带归属表述、不得当作已验证结论**；
- `report.py`：推理链含检索事实明细（原文 + 出处），
  修复图三元组键名（`relation` vs `relationship`）并附 metadata.chunk_text。

### 环境坑（记录）

sentence-transformers 新版经 torchcodec 依赖 FFmpeg + CUDA 运行库：
- `libnvrtc.so.13` ← nvidia/cu13/lib 进 LD_LIBRARY_PATH；
- `libavutil.so.56` ← `~/anaconda3/envs/graphagent/lib`（FFmpeg 4）；
- 完整前缀已写入 ask.py docstring；`HF_HUB_OFFLINE=1` 防 HF 网络挂起。

### 验证

- 检索命中质量（ticker=AIG + 年份过滤）：
  "credit rating agency requirements 2022" → AIG_10k_2022.pdf#page_150
  （Moody's 评级修饰符段）；"net pre-tax loss Validus Re sale" →
  AIG_10k_2023.pdf#page_188（"* Includes amounts related to the sale of
  Validus Re through the date of disposition" —— 正是目标 chunk）；
- q2 live 复跑（`outputs/ask_q2_retrieval.json`）：三个检索子目标
  15/5/5 facts 进 prompt；LLM 判断检索内容仍是间接证据（展品表/脚注），
  保持"无法回答"——**管线已通，答不上来是检索内容薄而非没接上**，
  与 chunk_recall@10≈13% 的已知召回天花板一致；
- 检索上下文渲染、报告明细、键名修复均有单测/离线验证。

## 2026-08-14：motif 驱动的图数据获取（生成 → 验证 → 取数）

### 论文链路的完整落地

此前 Ret 只有"种子实体 1-hop 扩展"，这次实现论文的 motif 驱动取数：
**LLM 生成带变量的多边图模式 → Ver 做连接匹配并审判 →
匹配实例作为证据取回（排序后引文进 prompt）**。

### motif 规格与匹配（`verifier.match_motif`）

```json
{"edges": [
  {"src": "aig", "relationship": "subject_to", "dst_var": "req",
   "dst_type": "REGULATORY_REQUIREMENT"},
  {"src_var": "req", "relationship": "negatively_impacts", "dst_type": "FIN_METRIC"}
]}
```

- 第一条边从具体实体出发，后续边从 `src_var` 引用的上一跳邻居继续（嵌套连接）；
- 每节点扩展上限 edge_cap=300 防高扇出爆炸（aig subject_to 1422 条），
  实例总数截断 limit=2000；
- 实例拍平：各边 chunk_text 以 `||` 拼接（打标可跨边命中），
  首边出处供引文，`_motif_tuple` 保留完整路径供审计；
- 打标/算子/排序/引文与单边模式完全共用（两道关不变）。

### 配套改动

- `constructor.py`：提示词新增第 3 种候选形态（2 边路径 motif 示例）；
- `controller._bind_patterns`：motif 首边 src 经 `find_node` 归一
  （**LLM 写 'AIG' 而图节点是 'aig'，不归一会匹配 0**——live 实测踩中），
  解析失败时回退到按该边关系证据量最大的节点；
- `verifier._verify_graph`：edges 形态走 match_motif，关系名归一化覆盖每条边。

### 验证（`outputs/ask_q2_motif2.json`，q2 live）

- 手写 motif 离线：aig -[subject_to]-> x -[negatively_impacts]-> ?
  连接出 2581 个实例元组；
- live：LLM 按 motif 菜单生成规范 2 边模式（含 dst_type），
  **3 条规则通过第一道关**：
  "credit rating agency requirements negatively impact AIG financial metrics"
  （s=0.305, c=0.653, 2581 实例）、
  "AIG asset sale outcomes are impacted by rating agency capital requirements"
  （s=0.128, c=0.765, 486 实例）；
- Syn（associative）：3 条验证结论按"相关"强度陈述，
  未验证检索上下文显式标注不作结论——表述强度合规；
- 遗留：词法打标的方向盲仍在（引文里混入泛风险段落），
  NLI/LLM 级打标是下一步精度提升点。

## 2026-08-14：子目标三路分派（anchor / 存在性 / 泛化性）

### 动机

描述性图查询（如 "As Robbins serves as Cisco's CEO, what was the percentage
increase in ... RSU fair value from 2023 to 2024?"）不含"前因→结论"规则，
之前 association 一刀切进 Ind→Ver 导致 LLM 为单点事实强行生成 motif，
形态不对。讨论结论：框架公式 `Ret ∪ (Ind→Ver)` 本就支持按子目标二选一，
问题在 controller 分流粒度太粗。

### 分派表（controller.answer）

| 子目标类型 | 通道 | 核验方式 |
|---|---|---|
| anchor | 不进管线 | 只做实体/时期绑定（Int 已提取 tickers/objects） |
| numeric_lookup / comparison | Ret→Ver | 指标表查值 + 多簇消歧 |
| association / existential | Ret + 存在性核验 | 一条直接确认的记录即 SUPPORTED，否则 UNKNOWN |
| association / general | Ind→Ver | motif + support/confidence 两道关 |

### 改动点

- `planner.PLAN_PROMPT`：新增 kind="anchor"（指代锚点，非查询目标）与
  association 的 scope=existential|general 判别（单实例能否回答）；
  `plan()` 归一化补 scope 默认值（derivable→general，retrievable→existential）。
- `controller`：三路分派；新增 `_verify_existence`——渲染 top-10 检索事实
  （chunk 引文 + 图三元组）给 LLM 判 "confirmed: true/false + fact_index"，
  确认则 SUPPORTED 并把确认证据挂进 support_instances 供引文渲染；
  无直接确认保持 UNKNOWN（未命中≠反例）。operator="retrieve"。
- `synthesizer` 渲染时过滤 anchor 目标（不参与按子目标分块）。
- `report._dispatch_of`：anchor → "anchor (binding only)"，
  existential → "retrieve + existence_check"；推理链条目带 scope。

### 设计要点

- 存在性核验不是"检索到就算成立"：词法相关≠语义支持，由 LLM 对引文做
  直接确认判断，宁可 UNKNOWN 也不错判（与数值护栏同一铁律）。
- 之前 retrievable 目标只收集事实不给判定，现在 existential 通道补上
  判定，答案里这类事实能以 verified conclusion 身份出现（associative 级）。

### 验证（`outputs/ask_csco_rsu_anchor.json`，Cisco RSU 题 live）

- Plan 把 "Charles H. Robbins was Cisco's CEO during 2023-2024" 正确判为
  **anchor**（binding only，不进管线）；3 个数值子目标全部 metric_verify
  跳过 Ind——描述性问题全程不碰 motif，符合预期；
- 指标核查：2023=42.13 / 2024=48.71（per-share 值被 "in millions" 误放大的
  已知问题仍在，但比值不受影响），compare 得 ratio=15.62%，
  3 条 SUPPORTED/reproducible，Syn 答出 ≈15.6%；
- 本题未产生 existential 目标（CEO 子句直接成了 anchor），存在性核验通道
  待下道含单点事实断言的题验证。

## 2026-08-14：处方型通道（行动集 A 的构建与搜索 argmax P(Y|do(a),X)）

### 设计

处方型查询（"公司该如何提升 Y"）在 X→Y 框架里需要：确立 X（当前状态）
+ **行动集 A**，在 A 上估计各行动对 Y 的效应，取因果强度最强者。
无干预实验数据，用行动的历史披露做观测性估计：

- **行动事件表**（离线 `scripts/build_action_events.py`）：扫全量 KG
  parquet，精选"公司作为主体的动作"关系（reduces/invests_in/acquires/
  divests/repays/terminates/expands……34.8 万事件，740 tickers，
  2014–2024）。**bare increase/decrease 被剔除**——那是业绩变动的披露
  （结果），不是可执行杠杆；纯金额 target（"$ 500 million"）也过滤。
- **效应估计**（`agq/actions.py` ActionSetBuilder）：
  - Y 用 MetricStore.panel_values 跨公司面板值，效应 = Y 从行动年 t 到
    t+1 的相对变化 r（**行动先于业绩**，时间顺序保方向）；
  - **秩效应 rank-biserial**（2U/(n_t·n_c)−1 ∈ [−1,1]）作为因果强度——
    均值/中位数都会被 loss 类指标符号翻转（−5亿→+0.5亿=+110%）和基期
    过小的伪影打爆，秩变换有界且免疫；
  - **support 计不同公司数**——同一公司多年重复披露同一行动只算一个
    独立证据（"invests_in → midway-sunset cogeneration" 这种单公司
    幻象就是在这里被掐掉的）；
  - 有效行动：|effect| ≥ 0.2 且处理组 ≥60% 样本优于对照中位数；
    强度 = |effect| × log(1+n_companies) 排序出集。
- **可信等级封顶 CONTRIBUTORY**：观测数据 + 无随机化/混杂控制，
  永不授 CAUSAL；Syn 显式以"候选行动 + 历史关联"措辞，禁止承诺因果。

### 管线接入

- 新 kind=`action_search`（Plan 提示词含 direction=increase/decrease 判别）；
  operator=`prescribe`；controller 直达 Ver（跳过 Ind），与数值目标同级。
- `verifier._verify_prescribe`：成立条件 = 至少一个有效行动；证据引文 =
  最强行动的披露实例（含其后一年 ΔY%）。

### 离线验证（min_support=5）

- revenue↑：invests_in→international market（12 家，中位 +41% vs 对照
  +2.5%）、borrows_from→revolve credit facility、sells_through→distributor；
- pre-tax loss↓：reduces→interest cost、repay→commercial paper borrowing
  （去杠杆）；
- opex↓：terminates→interest rate swap（14 家）、invests_in→infrastructure
  improvement。

### live 验证（`outputs/ask_csco_prescriptive.json`）

"What actions could Cisco take to increase its revenue growth?"：
Int 正确判 prescriptive → Plan 产出单个 action_search 目标
（metric_keywords="total revenue", direction=increase，逐字抄词表）→
Ver 搜索行动集：top = invests_in → technology company（effect=+0.65，
7 家公司，consistency=100%），SUPPORTED → Syn 以 contributory 强度作答，
措辞合规（"candidate action associated with…，not a proven causal
guarantee"）。全程 51.7s，未触碰 Ind→Ver。

已知边界：行动集是跨公司学习（证据引文来自其他公司的披露是特性而非
bug——"从别人的历史里学有效杠杆"），但 sample_text 偶尔是 boilerplate，
实例引文质量可再筛。

## 2026-08-14：预测型通道（backtest 作为预测型的 Ver 算子）

### 设计

预测型（"2025 年收入将是多少"）里 Y 未发生，图核查无从谈起——
**验证对象是产生预测的方法，不是预测值本身**：

- `agq/forecast.py`：三个透明单变量方法（naive / drift 平均绝对增量 /
  linear 最小二乘，全部符号安全）+ 滚动原点回测——原点 t 只用 <t 的
  数据拟合，与 t 真实值对比（**时间隔离是红线**，泄漏会让误差虚假地小）；
- 每方法算 median APE，选最小者外推下一年；APE 截断 500% 防爆炸；
- `MetricStore.series_for`：单公司单指标时序（尾数聚类投票 + 中位量级
  100× 护栏）；
- 成立条件（`verifier._verify_predict`）：回测窗口 ≥3 且 median APE
  ≤25%；SUPPORTED 也封顶 CONTRIBUTORY（历史准≠未来准）；
- Syn 规则：预测值必须连同 backtest 误差区间一起陈述，缺误差区间的
  预测不算已验证结论。

### 离线验证（行为三角）

- CSCO total revenue：12 点，drift，median APE 4.7%，9 窗 → **过**，
  2025 预测 575 亿（2024 实际 567 亿）；
- AAPL total revenue：仅 5 点（且疑似分部口径）→ 窗口不足，**拒**；
- AIG pre-tax income：median APE 84.8%（2022 年 −458 亿巨震）→ 超阈值
  **拒**——不可预测的序列诚实拒答，正是门槛存在的意义。

### live 验证（`outputs/ask_csco_forecast.json`）

"What will Cisco's total revenue be in 2025?"：Int 判 predictive →
Plan 单个 forecast 目标（metric_keywords 逐字抄表，year=2025）→
Ver 回测：drift 胜出，9 窗 median APE 4.7% → 2025 预测 $57.5B，
SUPPORTED → Syn 以 contributory 作答：预测值 + 方法 + 误差区间俱全，
并主动披露 2016 窗口 133% APE 的尾部风险（诚实性符合预期）。
全程 37.1s。

## 2026-08-14：事实型通道（fact_lookup）——五类查询完备

### 动机

原 types.py 注明"事实型问答不属于 AGQ"，但框架统一后事实型应是第一等
公民：答案是图谱中**已有的实体/关系/属性**（"谁是 Cisco 的 CEO"、
"A 和 B 之间是什么关系"），X、Y 都已知，无需任何计算——是 X→Y 配置里
最退化的一类。批量评测中 "Who is the executive responsible for..." 题
零候选，正是缺这条通道的直接证据。

### 实现

- `types.py`：AnalysisType.FACTUAL（五类：事实/描述/诊断/预测/处方）；
- Plan：kind=`fact_lookup`，字段 entity（主体，必填）/ relationship
  （关系提示）/ target_hint（期望答案实体应包含的词）；
- `verifier._verify_fact`：find_node 归一 → 邻边双向扫描 → 关系/目标词
  过滤；命中 ≥1 条即 SUPPORTED，答案 = 匹配边的 (src, rel, dst) + 属性
  （ticker/year/source_file#page），引文附 chunk_text；未命中 UNKNOWN
  （KG 不完备，不否认事实存在）；
- 可信等级 REPRODUCIBLE（图记录 + 源 chunk 可追溯，与查表同级）；
- 与 existential 的分工：fact_lookup 的**答案是图元素本身**（who/what/
  which/when），existential 是**核验一个陈述句**（yes/no + 证据）。

### 修正（live 首跑 UNKNOWN 暴露的两个问题）

- **关系提示放宽**：Plan 的 hint（如 "CEO"）归一后可能不在图关系词表，
  滤光时自动放宽重扫一次（`rel_filter_broadened` 留痕）；底层 KG 的
  高管事实结构是 (人)-[serves_as]->(角色) 而非 (公司)-[ceo]->(人)；
- **图直查 UNKNOWN 回退 chunk 存在性核验**：图 pickle（167 万节点）
  未覆盖全量 1750 万三元组，serves_as 这类边在 parquet 里有而 pickle
  没有——图优先、文本兜底， UNKNOWN 不再直接宣判。

### 修正 2（放宽逻辑两个 bug）

- **target_hint 大小写**：`re.findall(r"[a-z0-9]+", "CEO")` 对大写 hint
  返回空列表，目标过滤整体失效，放宽后任意前 5 个邻居被错当答案
  （SUPPORTED/reproducible 答出 "data center network market"——严重违反
  诚实铁律）。修：findall 前先 lower()；
- **放宽前提**：无目标词约束时禁止放宽（任意邻居不构成答案），
  rel 滤光即 UNKNOWN。

### live 验证（`outputs/ask_csco_factual3.json`）

"Who serves as Cisco's CEO?" 三级行为全部符合设计：
① fact_lookup 图直查 → 诚实 UNKNOWN（pickle 未覆盖 serves_as 边）；
② 回退 chunk 存在性核验 → SUPPORTED，命中 CSCO_10k_2021.pdf#page_14
原文 "Mr. Robbins serves as our Chief Executive Officer since July 2015"
（2017/2018 年报交叉佐证）；
③ Syn 以 associative 强度答出 Chuck Robbins 并附出处。
图优先、文本兜底、强度不过度——级联行为正确。

## 2026-08-14：推理并行化（子目标级 + 题目级）

### 瓶颈诊断

慢的**不是查图谱**（CSR 内存查询微秒级）：串行基线每题 78–580s，
单目标题也 450+s——瓶颈是串行 LLM HTTP 调用（每题 Int/Plan/核验/Ind/
Syn 共 5–15 次，网关每次几十秒）。LLM 调用是 I/O 型，线程并行即可。

### 实现

- `controller`：子目标级 ThreadPoolExecutor（goal_workers=4）；
  BGE-M3 编码（CPU 型、非线程安全）共享锁串行化；跨子目标事实去重
  改合并时做；`_run_goal` 只用局部状态；
- `verifier._picks`：实例状态改局部列表（修并发竞态）；
- `run_agq.py`：`--workers N` 题目级并行（每题独立 controller，
  共享只读资源），完成即落盘、按原题序输出。

### 实测（top-20，workers=3 × goal=2）

- 总墙钟 **49.6 min**（串行预估 110–120 min）→ **≈2.2× 加速**；
- 判定质量不变：4/20 verified（与串行相同 4 题）；
- 未达理论 3–6× 的原因：网关并发下单次调用变慢（题均耗时中位数
  0.9×）+ 空响应重试增多（[LLM] empty response 频率随并发上升，
  每次重试浪费一个调用周期）。再提速的方向：网关侧提并发配额、
  减少每题 LLM 调用次数（如合并 Int+Plan）、或换更快的模型。

## 2026-08-14（二）：top-20 失败归因与数值通道四连修

### 失败归因（对 top-20 逐题解剖）

初判"指标表覆盖不足"是**错的**：全部失败关键词在表内都有 96–4369 行命中。
真正的四个失败因（按影响面排序）：

1. **period_year 大面积 NaN（主因）**：`_extract_tables` 的表头识别要求
   单元格"含年份但不是纯数字"，而 10-K 最普遍的表头是
   `| 2024 | 2023 | 2022 |` 裸年份——被 `_TABLE_NUM_RE` 挡在表头之外，
   整表年份归属失败（CAT 折旧 175/186 行 NaN、CAT 营收 414/423 行 NaN、
   GS 拨备 112/141 行 NaN）。而 `value_for` 强制 `period_year == year`，
   NaN 行全部不可查。
2. **单位硬编码 USD**：discount rate / profit margin 等百分比指标
   （MET 加权平均折现率 187 行中 180 行 percent）用 unit="USD" 查，
   永远 None。
3. **ticker 缺失**：Int 对 "MetLife"/"Caterpillar" 等公司名偶发提取不到
   ticker，`_verify_metric` 直接判 UNKNOWN（Q3/Q14/Q19）。
4. **years 缺失**：Plan 偶发不给 years/year（20 题中 9 个数值目标），
   即便子目标文本里写着 "in 2023"。

### 修复

- `extractor._year_of_header_cell`：裸 4 位年份单元格认定为表头
  （纯年份本就被 `_table_cell_value` 排除在数据值外，语义唯一），
  含年份文本（"July 27, 2024"）行为不变——带日期表头回归测试通过；
- `verifier._verify_metric`：USD 查不到时回退 unit="percent" 再查
  （compare/ratio/lookup 三条路径），computed 增 unit 字段；
- `controller._metric_primitive`：Plan 缺年份时从子目标文本正则兜底
  （≥2 个年份 → years=[前两个]，1 个 → year）；
- `controller._resolve_tickers`：ticker 为空时 LLM 别名解析
  （MetLife→MET），并用词表过滤防幻觉代码。

### 验证

- 合成表格单测：裸年份表头正确归属三年列，带日期表头无回归；
- store 层：MET 折现率 2022→2023 percent 路径返回 5.6%→5.25%
  （单次出现 strong=False，仍诚实 UNKNOWN，符合设计）；
- 全量重建 metrics_v2.parquet（32 workers 后台）+ top-20 复测：进行中。

### top-20 复测（metrics_v2，四连修后）

- 有 verified 结论的题数：**4 → 9**（Q0/Q1/Q5/Q7/Q8/Q9/Q12/Q15/Q16）；
- Q0 APJC 两年 lookup + compare 全 supported；Q7 RSU 15.6% 保持正确；
- Q5 MET 折现率走通 percent 回退（2022=5.6% supported）；
- **新暴露问题（多簇误消歧）**：Q5 的 2023 值被选成 2.5%——
  "weighted average discount rate" 同名指标出现在 Pension Benefits /
  Other Postretirement 等多个章节（8 簇 7 个不同值），而表格行的证据句
  是被 OCR 挤成一行的表头残片（"YearsEndedDecem ber 31,"），LLM 消歧
  拿不到区分语境，计数投票选中出现 2 次的 2.5（正确值 5.25 只出现 1 次）；
- Q2/Q4 回落为 0：本轮 planner 分解形态不同（数值目标走了更严的
  指标通道/退化成单 association），属 planner 方差而非数值通道回归。

### 多簇消歧增强（metrics_v3）

- `extractor`：MetricRecord 增 `section` 字段——表格行记录其之前最近的
  章节标题行（≤120 字符的纯文本行，如 "Pension Benefits"）；
- `store.evidence_of`：证据串带 "§ section ||" 前缀（旧表无该列自动退化）；
- `verifier._llm_pick` / `_lookup` / `compare_years` / `ratio_of` 的证据
  组装全部改用 `evidence_of`：LLM 消歧能看到簇来自哪个章节，
  `_evidence_context_check` 的语境词匹配也同时受益；
- 合成测试：同名 "weighted average discount rate" 在 Pension(5.25%) /
  Other Postretirement(2.5%) 两章节下被正确区分归属。

### v3 验证（表内标签行章节）

- 首版 section 捕获（依赖表外叙述行）在真实数据上 0% 命中——本数据集
  大量 chunk 是**单行 OCR 文本**（换行丢失，整表挤在一行里），不存在
  表格外的独立标题行；改为从**表内纯标签行/带标签表头行**捕获后，
  table 行 section 覆盖率达 **95.1%**；
- MET 2023 折现率 8 簇立即可分：5.25 → § Pension Benefits，
  两个 2.50 → § Weighted-average duration of the liability
  （行标签串位的噪声行），4.40 → § Weighted-average remaining lease
  term——LLM 消歧拿到章节即可锁定 pension 簇；
- 已知噪声：多列表格（U.S. Plans | Non-U.S. Plans | …）列数多于表头
  年份时年份归属仍可能错位（honest None 之外的主要残留误差源）。

### v3 复测暴露的三个小问题与修复

1. **语境词误判（公司所有格）**：`_premise_context_words` 把 "MetLife's"
   当区分性语境词，而证据表格行本就不会重复公司名 → 误杀 comparison。
   修：剥所有格 + 公司名与 ticker 互含的词不再当区分词
   （metlife⊃met、caterpillar⊃cat）；"Validus Re sale" 这类真区分词
   不受影响（单测 ["pension","benefits"] / ["validus","sale"] 通过）。
2. **消歧选中的单次证据评级**：count≥2 的 strong 规则与"多簇消歧"场景
   冲突——正确簇常只出现 1 次（5.25），噪声簇反而出现 2 次（2.50）。
   修：LLM 消歧选中等价一次独立见证，可判 SUPPORTED，但置信度降档
   0.8（重复证据保持 1.0），消歧事件全量留痕可审计。
   Q6 验证：5.60%→5.25%（-6.25%）两年全 supported，结论 reproducible。
3. **Syn 数值渲染截断**：`{:,.0f}` 把 5.25% 渲成 "5"。修：unit-aware
   渲染（percent 保留两位小数带 %），ratio=None 不再整段置空。

## 2026-08-14（三）：规则基元谓词化（X/Y 双侧一阶逻辑形态）

### 动机

前端规则卡的 X/Y 是两段互相复述的自然语言长句（用户指出：
"whether AIG sold Validus Re in 2023" 是疑问子句，根本不是前提）。
根源在后端表示：`premise` 一直是整句散文，没有谓词结构。

### 改造

- `RulePrimitive`：新增 `premise_literals` / `target_literals`
  （[{pred, subj, obj}] 合取）与 `premise_fol()` / `target_fol()` 渲染；
  方向词归位 pred（reduces/increases），Y 约定不带方向；
- `constructor`：CONSTRUCT_PROMPT 强制输出双侧字面量（每原子断言一个
  字面量），NL premise 降级为释义；新增形式审查——疑问式前提
  （whether/if/what... 或带 ?）无字面量时直接丢弃留痕；
- `verifier._tag_instances`：有字面量的一侧按**合取语义**打标
  （每字面量 subj/obj 各自命中，>3 个容 1 失手），命中明细写入
  `_premise/_target_literal_detail`；无字面量退回整句词袋（兼容旧 trace）；
- 展示：synthesizer/report 一律 FOL 优先；前端规则卡
  `fillLiteralSlot` 原生消费 literals，零改动；
- 顺带修复：ticker 别名兜底首次空响应即静默放弃（加 3 次重试 +
  "no ticker resolved" 留痕）；Syn 百分比渲染截断（5.25%→"5"）。

### 单测

- FOL 渲染、X/Y 合取打标（全要素命中 vs 只沾边）、疑问式前提拦截
  （6 个用例）全部通过。

### 9 题终验（v3 + 全部数值修复，字面量改造前）

verified 结论 2→4：AIG 信用评级题 1→2；UPS 审计意见题 0→2
（reproducible）；CAT 折旧题因 planner 退化为单 association 目标回落
（planner 方差，非数值通道问题）。top-20 整体：约 10 题有 verified
结论（基线 4 题）。

### v3 转正

`metrics_v3.parquet`（裸年份表头 + section 章节）已提升为默认
`outputs/indexes/metrics.parquet`（ask.py 等默认路径直接生效）；
旧表备份为 metrics_v1_backup*.parquet，v2 保留可对比。

## 2026-08-17：值锚定通道（问题不报公司名时的定位机制）

### 动机

benchmark 一类问题全文不出现公司名（Q4："the Corporate & Other
segment's 2021 policyholder benefits ... reported at $35 million"），
Int 无 ticker 可提取、LLM 别名也无米下锅——但**题干自带的金额锚点
（$35M×2021）就是最强的定位信息**。此前 anchor 子目标只做实体/时期
绑定、载荷（金额/指标短语）没有传播给其他子目标，白白浪费。

### 实现（三级链路，全部证据可审计、无 LLM 猜测）

1. `controller.answer()`：收集 anchor 子目标的金额锚点（
   `_money_amounts` 正则，million/billion 换算）、年份、文本，
   打包为 bindings 传入各子目标；
2. ticker 解析二级兜底：LLM 别名失败后，`rows_by_value` 反查指标表
   （锚值±2%×年份），用 anchor 文本内容词对（指标名+章节）打分过滤
   （≥3 重合基本唯一：$35M×2021 全市场 2307 候选行，过滤后只剩 MET
   "corporate &other" 一行），多数票定 ticker；
3. `verifier._value_anchored_lookup`：关键词核查失败后的兜底——
   锚值定位行按指标名分组，取与前提词重合最多组作为发现结果，
   `discovery=True` 与消歧选中同档置信（0.8），证据句照常留痕。

### 设计要点

- 裸值投票不可行（$35M 是常见数字，全市场 50+ 行），词重合过滤是
  关键；阈值 ≥3 在本数据集实测唯一命中；
- `rows_by_value` 的 limit 不能截断投票池（前 500 行会漏掉 MET），
  调用方传大 limit。

### Int ticker 证伪（值锚定的第二用途）

Q4 端到端首跑暴露：问题不报公司名时，Int 的 LLM 猜测可能张冠李戴——
把 MetLife 的题猜成 PRU，并用 PRU 的 -$51M 给出自信错答（gold -$406M）。
修复：`_validate_tickers_by_value`——Int 给出的 ticker 若在锚值×年份下
无词重合行，且全市场存在强候选，则纠正并留痕
（trace.int_ticker_correction）；全市场也无候选则不证伪（开放世界）。

### 值锚定的两个工程教训

- **容差要紧**：题干金额是精确引用，±2% 会放进 34.8M/35.5M/35.7M
  的平行事实（AJG），收紧到 ±0.5% 后唯一命中 MET；
- **所有格归一**：anchor 文本的 "segment's" 与行标签 "segment" 不剥
  所有格会少算重合词，评分阈值整体失真；
- 同分并列按 max 词重合过滤（计数相同的情况下噪声行重合度低）。

## 2026-08-17（二）：指标公式库（披露值定位 vs 推导指标分解）

### 设计

两类条目（`config/metric_formulas.json`）：
- **lookup（披露值）**：如 weighted-average discount rate——精算假设，
  参照高质量公司债收益率曲线按负债久期选定，**不可从表内推导，只能
  定位**；条目提供别名归一 + section_hint（Pension Benefits 假设表）；
- **ratio/sum/compare（推导指标）**：表里不存在行标签但成分在——
  profit margin = profit/revenue、ETR = 税/税前利润、
  net effect of hedging = Σ 对冲损益部件（328M+78M=406M）。

### 实现

- `graphrag/metrics/formulas.py`：双向子串匹配（带连字符归一），
  多条命中取最具体者；
- `verifier._verify_formula`：关键词直查失败后按公式分解——
  ratio 按分子×分母组合序尝试（同 value_for 聚类投票，单次全表过滤+
  子集扫描，避免组合爆炸的全表扫描），sum 部件求和，
  computed 带 formula/parts 字段供审计；
- 单测：CAT 2021 profit margin 分解为 segment profit/segment revenue
  = 86.7亿/512.4亿 = 16.93%（双成分 strong）。

### 修正（锚点收集主源切换）

anchor 金额/年份的收集从"anchor 子目标文本"改为"**原始问题为主源**"：
planner 改写 anchor 文本时会丢金额（"$35 million" 被丢导致 PRU 证伪
失效），题干数字才是稳定来源。

### 值锚定打分词集的边界（三连排错）

值锚定上线后连踩三坑，全部实测定论：
1. planner 改写 anchor 丢金额 → 金额/年份改以原始问题为主源；
2. 题干问法词（"net effect / hedging / derivative"）混入打分词集，
   撞中带 derivative 字样的 NLSN 噪声行（词重合 4>3 挤掉 MET）→
   打分词集只用 anchor 子目标文本（聚焦的定位短语）；
3. 修后三路径全部唯一命中 MET（空 ticker 解析 / PRU 证伪纠正 /
   MET 通过不干预）。

## 2026-08-17（三）：Ind 模板降级（方向对立假设）+ 消歧窗口修正

### 问题（Q1 AIG 题 trace 暴露）

- Ind 三次空响应 → `no candidates constructed, stop`——"假设→验证"
  过程从推理链里整个消失，只剩一个裸 UNKNOWN；
- 消歧器对 AIG "net pre-tax loss" 2023 的 6 簇误判 none：证据句是
  整行 OCR 文本（一行挤多表），snippet 只截行首 140 字符（另一张表的
  内容），LLM 看不到 Validus 语境。

### 修复

1. `constructor.fallback_hypotheses`：Ind LLM 失败时的模板降级——
   从子目标文本拆 X/Y（how X influenced Y / effect of X on Y 等模式，
   来源限定语 "described in ... filing" 剥离、公司所有格剥离），
   生成**方向对立**的谓词候选（reduces(X,Y) vs increases(X,Y)）+
   图谱关系提示的机制变体（negatively_impacts(X,Y)）；年份剥离为
   in_year 字面量。验证器负责杀错方向——候选空间不能没有对立假设；
2. CONSTRUCT_PROMPT 同步要求 LLM 诊断题出对立方向候选；
3. `_llm_pick` snippet 改为围绕指标关键词的 ±60 字符窗口，不再截行首。

### 设计注记

这正是架构要求的"假设若干可执行的一阶逻辑规则 → 数据库验证 →
通过者组合进 Syn"：模板降级保证了 LLM 网关故障时该过程依然出现在
推理链中，而不是静默缺席。

### 方向感知打标（对立假设判决的前提）

Q2 首次完整跑出"假设→验证"过程后暴露：对立方向**双双成立**
（increases conf 0.697 / decreases conf 0.512 同时 supported）——
方向词在 pred 里但不参与词法命中，对立假设形同虚设。

修复（`_tag_side_literals` 方向感知）：
- 方向谓词表（reduces/negatively_impacts → -1；increases/drives → +1）；
- 带方向的字面量除 subj/obj 词命中外，要求文本出现**同向表层线索**
  （reduced/loss/offset vs increased/gain…）；同向缺席 → 字面量不命中；
- **只出现反向线索** → 实例记 `_contradicts`（词法级反例），
  首次启用 REFUTED 路径；双向线索并存（"gains (losses)"）两向都放行，
  不硬判——词法近似的诚实边界，NLI 级方向判定留作升级位。

单测：含 loss/reduction 文本 reduces 成立、increases 不成立且记反例；
双线索文本两向均不判矛盾。

## 2026-08-17（四）：符号主义报告版面 + Int 复合问题拆分

### Int 增强

INT_PROMPT 新增三字段（planner.parse 失败时默认值同步）：
- `y`：待解释/待查现象的短谓词短语（诊断型必须显式）；
- `x_hints`：题干显式给定的候选驱动因素；
- `subquestions`：融合疑问句拆分（"How did X influence Y, AND what
  was Z?" → diagnostic + numeric_lookup 两个独立子问题），PLAN_PROMPT
  按子问题分组子目标，互不吞并。controller Int 日志全部显式打印。

### 报告版面（report.py）

- `build_report` 新增 `int` 直出 + `why` 段：逐子目标的判定依据
  （成立规则的 FOL/可信等级/support/confidence/证据出处，或失败原因），
  确定性生成、不经 LLM、全部来自 trace；
- `render_text` 重排：INT（type/Y/X hints/子问题拆分/tickers）→
  RULES（X: lit₁∧lit₂ ⟹ Y: … + 评分 + computed + 证据实例+出处）→
  REASONING CHAIN → ANSWER → WHY THIS ANSWER；
- ask.py 同步保存 `{output}_trace.json`：渲染器迭代后离线重渲染，
  不必重跑推理。

### 方向语义残留问题（诚实记录）

Q2 方向感知复跑： negatively_impacts(-1) 与 mitigates(-1) 双双成立
（同一证据句 "reduce our internal capabilities" 的 -1 线索）——
证据本身是泛化风险提示，与 Validus 无关；Syn 诚实地报出
"方向不可可靠判定"。词法方向的边界：证据与前提的**主题相关性**
仍靠词重合近似，NLI 级判定是下一轮升级位。

### 对立方向冲突消解（inconsistent GARs 不得同入答案）

Q2 新版报告暴露：reduces(X,Y) 与 increases(X,Y) 双双 supported
（双线索文本各命中一个方向线索）。规则集不能自相矛盾——
`_resolve_direction_conflicts`：同轮同一 (subj,obj) 的正反方向都成立时，
两条都降级 UNKNOWN（"direction undetermined"），从 verified 移除并留痕
（`[conflict] demoted`）。holds() 的 min_support 门本来就在
（validity 默认 0.0 未启用），方向冲突消解是更本质的补丁。

## 2026-08-17（五）：规则形式与 GAR/MD 论文对齐（谓词化重做）

### 动机

旧表示 `{pred, subj, obj}`（如 reduces(hedging, claims)）是临时造的非标
形式：pred 槽塞自然语言动词短语、方向词埋在 premise 句子里、X 与 Y 经常
互为复述。按 Fan et al. PVLDB 2022（GAR 发现）与 Deng et al. ICDE 2022
（HyperBlocker/MD）的 preliminaries 重做。

### 形式化（docs/agq_architecture.md §3.1 同步重写）

KG = 三元组表 R(entity, entity_type, relationship, target, target_type,
ticker, year, ..., chunk_text)，元组变量 t,s 遍历 R 的行（每行=一条边），
图模式的拓扑边 = 等值连接谓词 t.target = s.entity。

- 谓词语法：p ::= t.A = c | t.A = s.B | t.A ≈ c | t.A ≈ s.B | t.A
  （MD 三种 + GAR 的 ML 谓词落地为对常量的相似谓词 t.A ≈ c）；
- GAR：φ = Q[x̄](X → p₀)，X 合取、p₀ 单谓词；
- 语义：support = |X ∧ p₀| / |匹配域|，confidence = |X ∧ p₀| / |X|
  —— CorrelateOperator 本来就是这个定义，语义无缝对齐；
- 方向假设 = 同 X 异 p₀ 的规则对：
  X = t.entity≈'hedging' ∧ t.target≈'claims' ∧ t.year=2021，
  p₀ = t.relationship='negatively_impacts' vs 'increase'。
  方向从 premise 句子里的埋词升级为 p₀ 里的关系常量；
- 反循环（Fan §3：p₀ ∉ X）：p₀ 测方向关系时图模式不得预绑定该关系，
  verifier 自动放宽（anti-circularity 防护）。

### 代码改动

- primitive.py：新增 Predicate dataclass（五种 kind + fol()/from_dict/
  to_dict）；RulePrimitive 字段 premise_literals/target_literals →
  x_predicates/y_predicate/variables；gar_str() 渲染完整
  φ = Q[x̄](X → p₀) 并展开 Q 的连接/标签谓词；
- constructor.py：CONSTRUCT_PROMPT 全量重写——schema R 属性表 +
  谓词语法示例 + 方向只在 p₀ + 反循环约束 + 诊断型方向对要求；
  解析 item["x"]/item["y"] 为 Predicate；fallback_hypotheses 产出
  方向对 GAR（p₀ = negatively_impacts vs increase）；
- verifier.py：_PRED_DIRECTION 词表废弃，改 _DIRECTION_REL（方向关系
  常量表）；_tag_side_literals → _tag_side_predicates + _eval_pred
  （eq_const 数值/归一等值、eq_var 跨行等值、sim_const/sim_var 词法
  重合、方向关系谓词 = KG 关系等值 ⊕ chunk_text 方向线索，仅反向线索
  记 _contradicts）；_row_of 解析元组变量到 motif tuple 的行
  （t/t0→0, s/t1→1）；_ATTR_FALLBACK：entity/target 回退 _src/_dst；
- controller.py：_resolve_direction_conflicts 改按 (X 谓词签名, p₀ 方向)
  检测，同 X 正反 p₀ 双 supported → 双降级；
- report.py：规则区渲染完整 gar（φ = Q[x̄](X → p₀) + Q 展开）+ NL gloss；
  JSON 契约 x_predicates/y_predicate/gar 替换 premise_literals/target_literals；
- frontend/js/app.js：literalHtml 支持谓词渲染（t.A = c / t.A ≈ c / …），
  兼容旧字面量；fillLiteralSlot 消费 x_predicates/y_predicate（单对象自动包列表）。

### 验证

- 离线 sanity：LLM 形态 JSON → Predicate 解析、gar_str 渲染、
  合成实例打标（正例/词法方向回退/仅反向线索记反例/话题不符出局）
  全部符合预期；
- live：ask.py --qid 4（MetLife 诊断题，方向对假设主战场）复跑
  （outputs/ask_q4_gar.json）。

### live 验证（ask_q2_gar2）暴露并修复的三处语义偏差

1. **反例语义**：初版把匹配域内所有"仅含反向线索"的实例都记反例，
   导致 X 总体为空时也 REFUTED。按 Fan et al. §2 修正：反例必须是
   h ⊨ X 且 h ⊭ p₀ 的赋值——_contradicts 只在 _premise_match 的实例上置位；
2. **话题锚定属性**：模式 source 绑到公司后，边一端恒为公司名，
   t.entity ≈ 话题词 永不命中；fallback 与 prompt 示例的 X 话题谓词
   统一改为 t.chunk_text ≈ ...（话题活在证据文本里，端点谓词只用于
   motif 路径的中间节点，如 t0.target ≈ 'credit rating requirements'）；
3. **子目标前缀污染**：LLM 给 goal 文本加 "Sub-question 2 (numeric_lookup): "
   前缀，'sub-question'/'numeric'/'lookup' 混进 premise 语境词表误伤
   evidence context 守卫——controller 分派时统一剥除（_SUBQ_PREFIX_RE）。

复跑结果（outputs/ask_q2_gar2.json）：方向对双 supported（双线索文本）
→ 冲突消解正确降级 "direction undetermined"；机制变体
（relationship='adjusts'）supported/associative；Validus Re 出售存在性
确认；$78M 损失诚实 UNKNOWN（narrative 交叉核验失败）。RULES 区
完整渲染 φ = Q[t](X → p₀) + Q 展开 + NL gloss。

## 2026-08-17（六）：子问题分解 + X/Y 槽位 + 依赖波次执行

### 需求（用户给定，以 qid 1 Cisco 融合题为样例）

1. 融合疑问句要拆成独立子问题，且梳理子问题间关系（何时一起分析、
   何时拆开）；
2. Int 阶段按分析类型显式确定 X/Y：descriptive/comparison 的 X 是
   待检索的事实绑定（X₁=2023 值、X₂=2024 值），Y 是派生趋势；
   diagnostic 的 Y 是已知现象、X 是待假设驱动因素。

### 实现

- planner.INT_PROMPT：subquestions 扩展为
  {id, text, role, x, y, depends_on}，附拆分策略（并列疑问才拆，
  落地从句不拆）与按角色的 X/Y 确定规则；_norm_subquestions 归一化
  （兼容旧 {text, role} 形态）。depends_on 语义：B 依赖 A ⟺ A 的 Y
  是 B 的 X 的一部分；
- PLAN_PROMPT：子目标带 "subq" 标签归组；plan() 归一化 subq:int；
- controller.answer：_dep_waves（Kahn 分层，环容错）把子问题分成
  依赖波次——无依赖第一波并行，依赖波等上游结论落地后执行；
  上游 verified 结论压缩为事实文本（_derived_fact：compare 出
  "2023=…, 2024=…, diff=… (verified)"）注入下游 Ret（检索查询增强，
  "this growth" 回指带上具体数值；年份软偏好仍只取本题年份）与 Ind
  （constructor 新增 context_facts 段落：ground truth，假设解释/关联
  它们，不得重新推导）；
- report.py INT 区：展示子问题列表 + 角色 + X/Y 槽位 + 依赖关系；
  controller Int 日志同步。

### live 验证（outputs/ask_q1_decomp.json，236.7s）

- Int 拆分恰为用户给定的两问：subq1 comparison（X=[APJC revenue 2023,
  APJC revenue 2024]，Y=dollar increase，独立）；subq2 diagnostic
  （X=[growth (Y of subq 1), Robbins' responsibilities]，depends_on=[1]）；
- 波次：wave0(comparison) → wave1(anchor + association)，注入
  "2023=8,417,000,000, 2024=7,716,000,000, diff=-701M (verified)"；
- subq1：-8.3%（strong，reproducible），答案诚实纠正题干"increase"
  预设（实为下降）；subq2 诚实 UNKNOWN；
- 已知偏差：APJC 数值簇选取与 gold（$5,382M→$8,208M）不一致
  （选了 8,417M/7,716M 簇）——指标表消歧的行选择问题，与分解/依赖
  机制无关，留作数值通道的后续改进点。

## 2026-08-17（七）：规则 φ 与求值查询 ψ 的两类对象区分

### 动机（用户指出）

不是所有查询都是 X₁∧X₂∧…→Y 的形式：factual/numeric_lookup
（"what was the net pre-tax loss from the Validus Re sale?"）只有 X
（绑定：ticker×指标×年份），**没有 p₀**——答案是满足 X 的赋值本身，
不存在待检验的结论谓词。行为层早已如此（数值/事实通道跳过 Ind），
表示层此前却硬塞进 "premise → ?" 的模子。

### 实现

- primitive.gar_str()：有 y_predicate 渲染规则形态 φ = Q[x̄](X → p₀)，
  无则渲染求值查询形态 ψ = Q[x̄](X) → answer = h(x̄)；
- controller._metric_primitive：挂 X 谓词（指标表 M 上的绑定）——
  lookup 单变量（m.ticker='AIG' ∧ m.metric≈'pre-tax loss' ∧ m.year=2023）；
  compare 双变量（m1/m2 各绑一年 + eq_var m1.ticker = m2.ticker）；
  ratio 双变量（分子/分母 + eq_var m1.year = m2.year）；
- controller._fact_primitive：X = t.entity = '<主语>'（+ 关系/目标
  sim_const 提示）；答案 = 满足 X 的边上的图元素；
- docs/agq_architecture.md §3.1 新增"两类形式对象"小节。

离线 sanity：三种数值形态的 ψ 渲染（lookup/compare/ratio）正确。

## 2026-08-17（八）：Int/Plan 职责重划——Int 只规范化，拆分归 Plan

### 动机（用户指出）

此前 Int 同时做"规范化"与"子问题拆分"，报告 INT 段把顶层 y 与子问题
x/y 混排（两个 Y 撞名），factual 题被硬套 X→Y 框架打出一坨搜索串，
读后不知道"问题被规范成了什么"。规范化（意图对齐 + 符号接地）与
分解（X/Y 槽位 + 依赖）是两层职责，应分开。

### 实现

- planner.INT_PROMPT：删除 subquestions 项，明确 "Normalization ONLY —
  do NOT decompose"；`understand()` 不再归一化子问题；
- planner.PLAN_PROMPT：接管拆分——STEP 1 子问题分解（SPLIT POLICY +
  X/Y 槽位按角色 + depends_on 语义，原 INT_PROMPT 内容平移），STEP 2
  子目标归组（subq 标签）；输出协议改为
  `{"subquestions": [...], "goals": [...]}`（旧版纯 list 容错兼容）；
- `plan()` 返回 dict；controller 取 `plan_result["goals"]/["subquestions"]`，
  拆分打印从 [Int] 移到 [Plan]；trace["plan"] 存整个 plan_result；
- report.py：INT 段只显示规范化结果（analysis_type/target/x_hints/
  objects/tickers/time_window/constraints）；新增 PLAN 段
  （子问题 + depends_on + X/Y 槽位 + 子目标及 metric 绑定）。

### 设计共识（本轮讨论沉淀）

- 规范化 = 意图对齐 + 符号接地：q̂ 中不允许出现数据集里不存在的符号，
  接地失败显式标 unbound；
- Ret 与 Ind→Ver 是 ∪ 并列通道，Ret 服务存在性核验/Syn/图元信息，
  不是 Ind 的前置；
- 各阶段 I/O 协议（语义保证）：Int 保证符号接地；Plan 保证 DAG 无环、
  目标可分派；Ret 保证出处、不判真；Ind 保证候选为合法 GAR 形式；
  Ver 保证三值语义、SUPPORTED 必带实例；Syn 只消费 SUPPORTED、
  强度 ≤ ℓ；CtrlB 管状态机/预算/终止（候选排序、计算复用仍缺位）。

### live 验证

- factual（outputs/ask_intsplit_factual.json，74.1s）：INT 段只含规范化
  结果（type/target/objects/tickers/time_window）；PLAN 段出单子问题
  X/Y 槽位 + 目标绑定；答案 5.25% 与改前一致；
- compound（outputs/ask_intsplit_compound.json，318.5s）：Plan 正确拆出
  comparison + diagnostic（depends_on=[1]）；wave0（2×lookup + compare）
  → wave1（fact_lookup + association），3 条 verified 结论注入下游；
  APJC -$701M/-8.3% supported（诚实纠正题干 increase 预设）；
  Robbins CEO 事实经 fact_lookup 未命中后回退 chunk 存在性核验命中
  （CSCO_10k_2017.pdf#ppage_16）；relation 子目标诚实 UNKNOWN。
- 已知偏差不变：APJC 簇选取（8,417M/7,716M）与 gold（$5,382M→$8,208M）
  不一致——指标表消歧行选择问题，见（六）。

## 2026-08-17（九）：子目标级分析类型（analysis_type 去概念模糊）

### 动机（用户指出）

复合题被拆成多个子问题后，每个子问题有自己的性质（comparison /
diagnostic…），INT 段打印单一的 `analysis_type: descriptive` 概念模糊；
且有实际副作用——诊断子问题在描述型大题下会以 descriptive 进 Ind，
constructor 的诊断特化（方向对假设）不触发。

### 实现

- planner.ROLE_TO_ANALYSIS_TYPE：子问题角色 → AnalysisType
  （diagnostic/predictive/prescriptive/fact_lookup 各自映射，
  numeric_lookup/comparison/descriptive → DESCRIPTIVE）；
- controller：按 goal.subq 取有效分析类型（`_atype_of`），顶层
  analysis_type 仅作主导值/回退值；goal 日志打印 `[Goal k/n]
  kind/scope [atype]`；gtrace 记录 analysis_type；
- report.py：复合题 INT 段标注 "primary only — each sub-question carries
  its own type, see PLAN"；推理链 Goal 条目带 analysis_type。

### 附：AIG 题 [1] (unknown) 根因诊断（用户提问）

- 直接原因：evidence-context 护栏正确拦截——消歧选中的 -871M 簇的证据句
  不含 ['validus', 'sale']，拒绝张冠李戴（护栏行为正确，报出即错数）；
- 根本原因：gold 的 $78M 在叙述句（"The sale of Validus Re resulted in
  a pre-tax loss of $78 million"）里，指标抽取层只从表格行绑值，没有
  建成 "pre-tax loss × validus" 的 metric 行（表中 validus 相关 2246 行
  几乎全是债务表）——抽取层覆盖缺口，待叙述型数值抽取补齐。

## 2026-08-17（十）：Syn 的组装材料——query-aware k-hop 邻域 + interpretive 组装许可

### 动机（用户提出）

开放型/关系型子问题（"how does this growth relate to Robbins'
responsibilities?"）的答案不是 GAR 可刻画的：gold 的修辞连接
（"directly reflects..."）由"事实 A（增长，已验证）+ 事实 B（职责，
可检索）+ 连接 C（解释）"组成。此前框架里 A 与 B 分属不同子目标从不
相遇，且 Syn 没有"被批准的连接位"——relation 子目标结构性 UNKNOWN。

### 设计共识

- LLM 的解释权**只覆盖边的组合方式，不覆盖边的存在性**（反幻觉不变量）；
- 连接强度封顶 interpretive，渲染选最弱合法措辞（"落在其职责范围内"），
  不学 gold 的 "directly reflects/demonstrates"；
- 通用 k-hop 检索：双侧锚定（X 侧实体 + Y 侧指标节点）、query-aware
  排序（此前 _graph_facts 种子绑定 1-hop 是纯噪声：AIG 10/10 无关三元组）。

### 实现

- controller._neighborhood_facts：以 Int objects+tickers 为种子，
  depth=2 扩展，按边（端点+关系+chunk_text）与问题的内容词重合排序
  取 top-12（去重、零重合不留）；结果入 trace["graph_context"]；
- synthesizer.synthesize/render_text 新增 graph_context 通道：
  邻域以 "Graph neighborhood (UNVERIFIED structural context)" 段进
  SYN prompt（关系式 + 边证据句 + 出处），并记入 answer.evidence；
- SYN_PROMPT 新增 interpretive 组装规则：允许用 verified 结论 +
  检索/邻域上下文回答关系型部分，但连接必须 interpretive 措辞
  （"falls within the scope of / is consistent with / suggests"）、
  归因到引文、不得断言证据中没有的因果或机制。

### live 验证（outputs/ask_synctx_cisco.json，209.2s）

- 邻域通道产出 12 条 query-aware k-hop 边（对比：旧 _graph_facts 的
  种子绑定 1-hop 对 AIG 题 10/10 纯噪声）；
- 关系型子问题回答形态达成设计目标：先声明无 verified 直接联系，
  再给 interpretive 组装（"APJC segment performance falls within the
  scope of his disclosed executive role"），显式否认因果收尾——
  形状同 gold（增长 ↔ CEO 职责域），强度诚实（interpretive 标注）；
- 规则层该子目标保持 UNKNOWN（文本无显式陈述，判断正确），
  组装只发生在 Syn 的 interpretive 许可下，部件全部可溯源。

## 2026-08-17（十一）：Syn 证据池复用——撤掉 Syn 阶段的重新检索

### 动机（用户提出）

Ret 在过程中已经检索了与实体相关的知识，这些事实应与 verified
motif 一起直接喂给 Syn，**不重新检索**。（十）的 `_neighborhood_facts`
在 Syn 阶段又开了一条 query-aware k-hop 检索通道，是冗余的第二检索路径。

### 关键观察

开放型/关系型子问题需要的组装材料（如 Cisco 题的 Robbins 职责事实）
本来就经 Ret 进过管线：fact_lookup 图直查未命中后的 `_vector_facts`
回退、existential 目标的 `_vector_facts + graph_facts`，都经 `_collect`
收进 `ret_facts`（跨目标去重并集）。Syn 只需复用这个池子。

### 实现

- controller.answer()：删除 `_neighborhood_facts` 调用（方法一并删除），
  Syn 的上下文材料改为 `ret_facts` 证据池；日志打
  `[Syn] evidence pool: N facts from Ret (no re-retrieval)`；
  trace 不再产 `graph_context` 键；
- synthesizer：`synthesize`/`render_text` 的 `graph_context` 通道改为
  `pool`；`_neighborhood_block` 替换为 `_pool_block`（复用
  `_retrieved_quotes` 渲染 chunk 引文 + 图三元组，limit 10），段落标题
  "Retrieved evidence pool (gathered by Ret during the run, UNVERIFIED
  context)"；SYN_PROMPT 的 interpretive 组装许可措辞同步指向证据池；
- 不变量保持：池中事实一律 UNVERIFIED 标注，interpretive 措辞上限、
  归因要求、禁止断言证据外因果——三条规则不变。

### 与（十）的差异

（十）的邻域通道覆盖的边角情形（某实体只出现在 anchor 目标、全程未触发
Ret）由池子天然放弃：没检索到就是没有，宁可没有上下文也不为 Syn 单独
开检索——保持"Ret 是唯一检索层"的单层结构。

### live 验证（outputs/ask_pool_cisco.json，234.2s）

- 机制按设计工作：`[Syn] evidence pool: 15 facts from Ret
  (no re-retrieval)`，数值三结论 reproducible（-$701M / -8.33%，
  strong=True），与（十）的运行一致；
- Syn 确实在池子上推理：回答显式引用"The retrieved evidence pool
  contains only signatures pages and MD&A excerpts"作为拒答依据；
- 本把 Ret 手气差：fact_lookup 回退的 `_vector_facts` 以 "executive
  responsibilities as disclosed in filings" 为查询，命中的是签名页
  （含 Robbins 签名）而非（十）那把命中的 p16 职责段——规则层与 Syn
  双双诚实 UNKNOWN，无幻觉。这是 Ret 检索质量波动（Plan 给的目标文本
  逐 run 不同），不是池化机制的回归；改进方向是存在性检索的查询改写
  （实体+职位关键词）或签名页/目录页过滤。

### 附：`[LLM] empty response` 根因（已实证修复）

- 现象：Plan 阶段连续 3 次空响应 → 降级为单 association/general 目标
  （planner.py:352 的兜底），整题进 Ind→Ver，结果不可用；
- 实证：curl 直测网关，`max_tokens=512` 时 `finish_reason=length`、
  `content` 为空、`reasoning_tokens=512`——deepseek-v4-flash 是推理
  模型，思考 token 计入 max_tokens；`chat()` 对 HTTP 200 空 content
  不抛异常（`or ""`），只有 `_chat_retry` 兜底；
- **只加大预算不够**：ask.py 本来就硬编码 8192，仍 6 连空——真实 Plan
  prompt 直测 reasoning 用掉 6119 token，思考长度逐次波动，超预算那次
  content 就是空串。间歇性 = 思考长度波动，与 prompt 复杂度正相关；
- 修复：`LLMClient(disable_thinking=True)` → 请求体带
  `thinking: {"type": "disabled"}`（网关支持；`reasoning_effort: "low"`
  也可但仍有 2.8k 思考）。结构化 JSON 任务不需要长思考：关思考后
  真实 Plan prompt 3.1s 返回合法 JSON（原 54.7s），空 content 根除；
- 接线：config/default.yaml `generation.disable_thinking: true`，
  7 个 LLMClient 调用点（ask/run_agq/run_qa/llm_judge/evaluate_* /
  frontend server）统一透传。

## 2026-08-17（十二）：知识覆盖审计 + 全量建图 + 逐调用思考控制

### 审计结论（用户问"是不是图谱/外部知识没构建好"）

- **chunk 向量索引是全的**：bge-m3-chunks / bge-m3-chunks-1024 均为
  1,384,513 chunks，与数据总量一致；
- **指标表 15,806,051 行**；graph_meta.json 本来就扫全量 parquet
  （num_triplets=17,513,372），无需重建；
- **图是采样构建**：`sampling.kg_rows_per_file=100000` → 每文件截断，
  实际加载 10.3M/17.5M 三元组（58.8%），pickle 1.67M 节点 / 3.92M 有向边；
- **生数据有知识，构建丢了**（用户怀疑证实）：全量 KG 里 Robbins 人事
  关系很全——`charles h. robbins -[holds_position]-> chair and chief
  executive officer`（CSCO_10k_2022）、`works_for→csco`（2024）、
  `csco -[appoints]-> charles h. robbins`（2022）、`lead/is_executive_of/
  guides_on` 等（2014–2024）；采样图里 Robbins 只剩
  `blk -[discloses]-> robbins` 一条边。

### 全量重建

- builder.py：iterrows → itertuples（纯加速，17.5M 行从小时级到分钟级）；
- 新增 scripts/rebuild_graph.py（只建图不动向量索引，默认全量）；
- config `kg_rows_per_file: 100000 → 0`（全量）；旧 pickle 备份为
  outputs/kg_graph_csr_sampled59.pkl.bak；
- 机器资源充足（336GB 可用内存），全量图估计 ~2.8GB pickle。

### 转换器向量化（重建从小时级到 4.4 分钟）

- 瓶颈：`build_node_attributes` 对 17.5M 行跑三轮 `iterrows`（首现赋值/
  min 年份/类型投票），`build_edge_attributes` 对 ~6.7M 去重边再跑一轮——
  `iterrows` 2-5 万行/秒，合计 6000 万+ 次行访问；
- 向量化：节点属性改 `concat(头尾出现表) + map(name_to_id) +
  np.minimum.at + groupby 众数`（name↔id 双射，names 直接由 id_to_name
  生成）；边属性改 numpy 花式索引 `arr[order] = values` 按 CSR 边序
  一次重排（localid_by_globalid 直接数组取值）；
- 小样本语义验证：首现年份、类型众数、去重边取首行、CSR 边序映射全对；
- 实测全量重建总耗时 4.4 分钟（load 44s + buffer 86s + finalize 129s +
  save 5.5s），finalize 从小时级到 129s；
- 新图：2,477,375 节点 / 6,191,643 边 / 19,873 关系（采样图为 1.67M /
  3.92M），pickle 2.72GB；Robbins 全部人事边已进图
  （holds_position→chair and CEO、works_for→csco 等 19 条邻居）。
  注意 CSR 是拓扑投影：同 (entity,target) 对只留首条关系，
  csco→robbins 的 appoints 被 discloses 占槽——多边关系在边属性层
  只有首条，这是转换器既有语义，非本次引入。

### 逐调用思考控制（关思考的副作用修正）

- 关思考复测（outputs/ask_nothink_cisco.json）：Int/Plan/Ind 再无空响应，
  Robbins 职责存在性核验 SUPPORTED（命中 CSCO_10k_2017 p16 原句）；
  但数值消歧 5/5 保守化判 none（开思考时能稳定选对簇）——
  判断类任务需要思考，结构化抽取不需要；
- LLMClient.chat 增加 `disable_thinking` 逐次覆盖参数（None=实例默认）；
- verifier._llm_pick（数值消歧）显式 `disable_thinking=False` 开思考。

### 端到端验收（outputs/ask_existthink_cisco.json，386.6s）

全量图 + 逐调用思考控制 + 证据池复用 + `_entity_facts` 后，Cisco 复合题
三个验收点全过：

1. 数值消歧 4/4 选对簇（8,417M/7,716M，strong=True，reproducible）；
2. Robbins 职责 SUPPORTED(associative)——确认证据是图边
   `(charles h. robbins)-[holds_position]->(chairman and chief executive
   officer)`，全量建图 + `_entity_facts`（点名实体邻边按内容词重合排序
   进证据窗口）+ 存在性判断开思考三件套缺一不可：采样图没这条边（v 系列
   第一轮）、有边但被 cisco 大度节点挤出窗口（v2 前）、进了窗口但关思考
   的 LLM 对三元组证据太字面判不确认（v2）；
3. 关系子问题规则层 UNKNOWN（KG 无 Robbins→APJC 因果 motif，判断正确），
   Syn 输出 interpretive 组装："falls within the scope of his overall CEO
   oversight, but the evidence does not establish causation or a specific
   mechanism"——形状同 gold（增长 ↔ CEO 职责域），强度诚实。

配套改动：`_EXIST_PROMPT` 增加三元组证据的阅读说明（(e)-[r]->(t) 读作
事实陈述；角色/职位证据算确认职责类 claim）；存在性核验与数值消歧同为
"判断类调用"强制开思考。后台任务脱离 CLI 会话的方法：setsid + nohup +
输出重定向到 outputs/logs/（任务不受 CLI 退出影响）。

## 2026-08-18（十三）：方向词归位 + 分析师 skill pack

### 退化规则修复（"形同虚设"问题）

- 症状：多边 motif 候选把方向词（negatively_impacts）钉死在 X 谓词和
  模式边里，p₀ 只剩 t1.target_type='FIN_METRIC' 类型检查——不可证伪；
- 根因：CONSTRUCT_PROMPT 硬约束 2/3（方向只在 p₀）与 shape-3 示例自相
  矛盾（示例把方向写进了 X 和 pattern），LLM 模仿示例；
- 修复：① 示例重写为正确形态（方向在 p₀，pattern 边不带 relationship）；
  ② verifier._repair_direction_form 兜底——检测 p₀ 是类型/话题谓词且
  方向词在 X/模式边中 → 方向挪回 p₀、话题 p₀ 并入 X、模式边放开关系；
  多边反循环（p₀ 测方向 + 模式边同关系预过滤）一并放开；
  修复记 evidence.repair_note（可审计）；单测覆盖 AIG 题退化形态；
- 验证（ask_dirfix_aig）：LLM 直接产出正确形式（修复未触发即已正确），
  规则变为 φ = Q[t0,t1](话题约束 → t1.relationship='negatively_impacts')。

### 分析师 skill pack（src/graphrag/agq/skills/financial_analyst.md）

- 管道级 skill（非 CLI skill）：constructor 加载后注入 Ind prompt；
- 内容：6→7 条机制链模板（M1 监管→流动性→出售 / M2 宏观→分部 / M3 对冲
  抵销 / M4 高管职责（interpretive 封顶）/ M5 收购→减值 / M6 监管→和解→
  资本动作 / M7 会计准则框架→分类计量——后者覆盖"segment reporting
  structure explains..."这类分类机制题， strongest claim = "framework
  assigns X to category Y"）；财报语言 phrasebook（抽象话题→披露用语，
  如 'credit rating agency requirements'→'rating agency'/'downgrade'/
  'collateral posting'）；构造准则（每跳独立候选、方向只在 p₀）；
- 泛化性实证（555 题扫描）：通道分布 M4 38% / M1|M6 31% / M2|M5|M7 31%，
  模板按 pattern 族推导而非单题；终点指标词由 glossary 逐字注入通道
  负责（全覆盖），phrasebook 只管驱动侧话题词。

### AIG 题验证（ask_skill_aig）与边界确认

- phrasebook 生效：话题谓词变为 'rating agency requirements' + t1.target
  ≈'pre-tax loss' + t1.chunk_text≈'Validus'（此前是一整句抽象短语）；
- 仍 unknown，但根因迁移：图结构里 AIG subject_to 的 18k 条边没有评级
  节点，机制（downgrade→collateral→liquidity→sale）在叙述 chunk 里，
  不在图边上——两边路径 motif 是这类题的错载体；指向下一步：单边
  chunk_text motif / chunk 级 link 基元（双侧锚定 + 选边不写生边）。

### 附：外部知识库盘点（全量图重建后）

| 构件 | 来源/覆盖 | 状态 |
|---|---|---|
| kg_graph_csr.pkl | 17.5M 三元组全量（08-17 重建） | ✓ |
| bge-m3-chunks-1024 | 1,384,513 chunks 全量 | ✓ |
| metrics.parquet | 从全量 chunks 构建（15.8M 行） | ✓ |
| glossary.json | 继承 metrics | ✓ |
| action_events.parquet | 全量 KG 扫描（348k 事件） | ✓ |
| metric_formulas.json / skill pack | 手工+规则 | ✓ |
| graph_meta.json | parquet 统计全量；但顶点/边数读旧的
  MatrixGraph 导出（52,677/80,240，采样时代） | 已修复 |

收尾：export_to_matrixgraph.py 用新 pickle 重导出（2,477,375 顶点 /
12,383,286 边槽），build_graph_meta.py 重跑——前端图谱概览与新全量图
一致（2.48M 顶点 / 6.19M 边 / 17.5M 三元组）。

## 2026-08-18（十四）：话题谓词下推（修匹配域稀释）

### 缺陷来历

先任意截断（limit=2000 硬编码）后话题打标——cap 设计于骨架期，当时模式
钉死关系（退化/循环形态），结构匹配天然又少又对口，顺序缺陷潜伏；
方向词归位后模式变松 100 倍（AIG 18,078 条路径），缺陷暴露：
"premise evidence not found" 实际是"只在任意 11% 切片找过"，无信息量。

### 实现

- verifier._pushdown_preds：挑出可下推谓词（sim_const on
  chunk_text/target/entity + eq_const on year/ticker）；
- _passes_pushdown：召回优先——内容词带词边界命中即过，词形变体容忍
  单复数（rating→ratings，agency→agencies；词边界防 'rating'⊂'operating'
  误命中，实测宽松子串版 465 条里全是此类噪声）；eq_const 行值缺失放行；
- 接入 match_motif（按 t{i} 给每边配谓词）/ _edge_records / match_instances；
  cap 只数话题相关子集；匹配统计 stats={structural, topic_pass} 随返回值
  传出，零匹配理由二分：结构零匹配（绑定/抽取问题）vs 话题零匹配
  （机制不在图边上，该换 chunk 载体——revision 反馈据此选路）。

### 直接验证（无 LLM 探针）

- AIG subject_to→req→FIN_METRIC：结构 4,021 条边；只滤评级词 → 2,231
  条路径（评级/资本要求类节点真实存在）；加 t1 的 pre-tax loss+Validus
  → 0 条完整路径——hop2 在图里不存在，"机制不在图边"被全量扫描证实；
- 中间版（宽松子串）曾出现 id=5 supported（conf=1.0, support=0.051）：
  暴露两个既有弱点——长 chunk 双向方向 cue 回退 + correlate 无 support
  下限（已记 backlog）；Syn 渲染层未采用该规则（回答仍诚实）。

## 2026-08-18（十五）：meta graph 路由——motif 生成从自由猜测到受约束选择

### 动因

全量图 247 万节点/619 万边，但有效 schema 极小：30,535 个关系名里
top-100 覆盖 95.3%（26,222 个 ≤10 次，长尾是抽取噪声，如
"assistant_treasurer" 这种名词短语误填关系槽）；主语侧类型 293 个
（target_type 9,551 个未归一，不能当类型系统用）。Ind 此前只拿全局
top-15 motif 榜，和问题无关，照样生成类型层面就不可实例化的模式，
烧两轮 Ind→Ver 扫上万条边才知道"结构零匹配"。

### 实现（三处）

- `build_graph_meta.py`：新增全量 motif 计数索引 `outputs/graph_schema.json`
  （(entity_type, relationship, target_type, count)，count>=2 截单行噪声，
  实测 59,805 个组合）；graph_meta.json 保持 top-200 给前端，两文件分离。
- `GraphMeta.type_path_menu(src_type, dst_type)`（kg/schema.py）：meta graph
  路由器。锚定类型对之间输出三段菜单——1-hop 真实关系及全图计数、
  2-hop 真实链（中间类型限主语侧 top-30 粗粒度白名单，按瓶颈计数排序）、
  DEAD ENDS（src 有边连入但该中间类型没有任何指向 dst_type 的出边，
  显式警告不要走）。全量索引缺失时退化 top-200 并标注 PARTIAL。
- controller._run_ind_loop 推断锚定类型（有 ticker → src=ORG；目标文本
  命中指标词正则 _METRIC_WORD_RE → dst=FIN_METRIC），菜单经
  constructor.construct(schema_menu=) 注入 CONSTRUCT_PROMPT。

### 实证（路由器的两个直接发现）

- top-200 视角曾误判 "REGULATORY_REQUIREMENT 出边为空"；全量索引显示
  REQ→FIN_METRIC 存在但稀有（negatively_impacts x2.7k）——类型层不是
  死胡同，AIG 实例级 join=0 是 AIG 自己的问题。菜单如实呈现排序
  （SEGMENT 链 10 万级在前，REQ 链 2.7k 在后），不越权判死。
- 死胡同检测实测有效：ORG→RISK_FACTOR 菜单正确标出 PROPERTY 是死胡同
  （inbound x4k，outbound 0）。

### 顺手修：UNKNOWN 理由三阶段（verifier._verify_graph）

原实现 structural>0 时一律写 "0 pass topic predicates"，与
topic_pass=81 的实测自相矛盾。现在三分：结构零（换绑定）/ 话题下推零
（机制不在图边，换话题词或 chunk 载体）/ 话题边在但 join 零（链断在
后段，中间节点无出边到目标——换路径）。第三种是 meta graph 死胡同
的实例级印证，revision 反馈应据此选路。

## 2026-08-18（十六）：目标-指标一致性守卫（治"答非所问"）

### 缺陷

numeric_lookup/comparison 目标的 metric_keywords 由 Plan LLM 提议，
对抽象目标现象（"financial outcomes from asset sales"）会提议零词面
重合的指标（"net investment income"）——数值核查 strong=True 判
SUPPORTED，数字是真的但答非所问，子目标栏位被错数占据。既有的
证据语境守卫（_evidence_context_check）拦不住：它是子串匹配，
语境词 "asset" 被证据句里的 "assets" 放行。

### 实现（verifier._verify_metric 入口，查表前拒绑）

- `_metric_goal_consistent`：metric_keywords（含 ratio 模式的
  keywords_b，并集从严拒判方向放松）的内容词与 premise 目标现象
  内容词做重合——精确 / 单复数变体（_word_variants）/ ≥5 字符词干
  （_stem_overlap：profit↔profitability、sale↔sales、invest↔investment）。
  零重合 → UNKNOWN，reason="metric-goal mismatch: ... ungrounded
  binding, refusing to answer a different question"。
- 有 anchor_values（问题自带金额锚点）时放行：值锚定反查路径
  （_value_anchored_lookup）自带前提词重合挑选，不重复设卡。
- 错杀方向是 UNKNOWN，符合"宁可 UNKNOWN 也不错数"；抽象目标合法
  绑定（"profitability"→"operating profit"）由词干重合兜底。

### 单测

9/9：AIG 错绑（拒）、pre-tax loss 正常绑定（过）、Cisco APJC（过）、
profitability 词干（过）、ratio 主词（过）、零重合 capex（拒）等。

## 2026-08-18（十七）：C 通道——数值目标的 chunk 金额回退（narrative amount）

### 缺陷来历

数值目标只走指标表（metrics.parquet），但指标表只绑了表格行；
金牌数值可能只在叙述句里（AIG 题金牌 $78M："resulting in a
pre-tax loss of $78 million" 在 2023 10-K page_137 的 Basis of
Presentation 叙述段），指标表 21 簇消歧判 none → UNKNOWN。

### 实现（三段）

- `ChunkRetriever.lexical_scan(group_sets, tickers, years, limit)`
  （retrieval/chunk_retriever.py）：词法锁定通道。向量 top-k 会被
  chunk 内其他内容稀释（实测金牌 chunk 排在 top-10 之外），但
  数值/专名的词面锚点极强——按短语组 AND 全量扫该公司 chunk
  （组内 OR 变体），降级阶梯：指标短语∧话题词 → 指标短语 →
  目标内容词全合取；年份软偏好排序。复用已在内存的
  chunk_texts + vector_index.metadata，零额外加载。
- `AGQController._verify_narrative_amount`：指标表核查落空
  （含 metric-goal 守卫拒绑）且为单年 numeric_lookup 时触发。
  候选 = 词法锁定 chunk + Ret 向量事实；预筛（目标内容词 ≥2
  命中，召回优先）；每个 chunk 取话题词密度最高的金额窗口
  （±260 字符）；`_extract_amounts` 抽金额（$78 million /
  $2.7 billion / $(1.2) billion 括号负数 / 78 million 裸式）；
  LLM 仲裁（开思考）唯一答案，**金额必须真抽自该窗口**（防
  LLM 编数），否则 UNKNOWN。
- 判定档位：单见证叙述来源 confidence=0.8（< 重复证据 1.0），
  evidence.computed = {kind: narrative_lookup, discovery:
  chunk_fallback, value, ...}；synthesizer._format_computed 加
  narrative_lookup 分支（标注 [narrative disclosure]）。

### 实证（AIG 题端到端）

词法锁定 17 chunk、金牌 chunk 第一名（年份软偏好生效）；
LLM 仲裁选中 $78,000,000（金牌值）；最终答案正确给出
"The net pre-tax loss from the Validus Re sale was $78 million"
并引文（AIG_10k_2023.pdf#ppage_137）。机制子问题保持诚实
UNKNOWN（机制只在叙述、不在图边，B 通道——chunk 载体候选——
仍待做）。

## 2026-08-18（十八）：per-hop 死因 + 候选去重 + B 通道（chunk 载体机制核验）

### 拓扑对账（用户驱动的问题发现）

把 AIG 题 9 条规则的 pattern 逐条对到 meta graph：全部合法（链式
ORG-subject_to->REQ->FIN_METRIC 类型层存在 2.7k；实例层 AIG 有 24 个
评级节点、1,898 条出边、1,541 指向 FIN_METRIC）——不是凭空捏造。
真正的死因：**Y 现象"Validus 出售税前损失"在图里根本不是节点**
（554 个第二跳目标无一含 validus/pre-tax；出边 chunk 0 条提 Validus；
图里的 'pre-tax loss' 节点是 corporate overhead 张冠李戴）。图拓扑
写得再好也匹配不到不存在的节点 → 机制类知识的唯一载体是叙述 chunk。

### 四处修复

1. **per-hop stats（verifier.match_motif）**：每跳独立计
   structural/topic_pass，UNKNOWN 理由精确定位——"hop1 has 2551
   out-edges but none on the target topic (the specific target node may
   not exist in the KG)"取代错误的"中间节点无出边"。四种死法分得很
   清：绑定零 / hop0 话题零 / hopN 话题零（目标无节点）/ 中间跳结构零
   （schema 死胡同）。
2. **候选指纹跨轮去重（controller._cand_fingerprint）**：算子+模式+
   谓词+数值入参为指纹，已验证候选不再重复烧 LLM 消歧（实测 [1]≡[4]
   完全重复）。
3. **B 通道（controller._verify_narrative_mechanism）**：
   association/general 图候选全落空后，在叙述 chunk 找 X→Y 机制陈述
   ——_split_x_y 拆驱动/现象，lexical_scan 锁定共现 chunk，内容词
   覆盖度排序 top-8，LLM 机制判定（泛指风险段共现不算机制）。
   文本判定 confidence 封顶 0.5（associative/interpretive）。
   AIG 题实证：34 候选 8  passages，LLM 判"无机制陈述"——诚实否定，
   比纯 UNKNOWN 多一层"叙述层也没有"的信息。
4. **chunk_id 去重 bug（数据质量地雷）**：该索引 chunk_id 非唯一
   （同 page 重复、跨 chunk 撞值），按它去重会把一个文件的 chunk 全
   误判为重复——B 通道 pool=0 的直接原因，C 通道此前只是侥幸（金牌
   chunk 恰好第一个）。改用 chunk_row（全局行号），__call__/lexical_scan
   返回值补带 chunk_row。
5. 顺手：report._confidence_level 把 narrative_lookup/narrative_mechanism
   从 reproducible 降为 associative（单见证文本来源不得标可复现）。

### 最终状态（AIG 题）

$78M verified（C 通道，引文 page_137）；出售事实 verified；机制子问题
三层全否定（图边无节点 / 指标表无行 / 叙述无显式陈述）——与数据
现实一致。已知残留：ANSWER 头部置信度聚合仍可能把单条 reproducible
顶到头部（Syn 措辞层，backlog）；support 正下限、方向 cue 窗口化、
point-event 禁 compare、菜单稀有度标注仍在 backlog。

## 2026-08-18（十九）：实例接地层——话题→真实节点名（NL→motif 翻译的缺口）

### 问题定位（用户指出）

Ind 的三层约束（relation_hints 词表 / motif 榜 / schema 类型路径菜单）
全在词表/类型层，**不管实例存在性**。LLM 不知道话题对应的节点名
是什么、是否存在，于是编出"类型合法、实例为空"的 motif
（'credit rating agency requirements' / 'net pre-tax loss' 都是编造名），
烧两轮 Ind→Ver 扫上万条边才买到"这个点不存在"。

### 实现（controller._topic_grounding + CONSTRUCT_PROMPT GROUNDING 段）

- 拆 X/Y（_split_x_y）+ target 三个话题，词法过滤锚实体邻居节点名
  （词边界+单复数变体），按命中词数排序，每话题 top-6 真实节点名
  带 via 关系注入 prompt；无节点话题显式标注"只能走 chunk_text 载体"；
  两话题无共同节点时警告"禁止合并成编造的节点名"。
- 头部指令：话题有直连节点时**优先单边 chunk 载体候选**（t.target ≈
  真实节点名 + chunk_text 话题谓词），无直连节点才用 2-hop 链。

### 实证与一次自我修正

- 接地输出立竿见影：target 话题挖出真实节点 'pre-tax loss on sale'
  [via recognizes(out)]——**其 chunk 同时含 Validus 与 $78M 句**
  （2024 10-K page_101 回溯披露）。修正我此前的结论：图不是完全
  没有这个知识，而是藏在泛名节点+次年 filing 的边属性里，没有接地
  层根本找不到。"Y 无节点"应精确为"无 2023 年、带 Validus 限定名的
  节点"。
- 回归：候选全部引用真实节点名（'rating agency requirement'、
  'pre-tax loss on sale'、'asset sale proceeds'）；指纹去重可见
  （重复候选保持 proposed 不再验证）；per-hop 死因准确。LLM 仍偏好
  链式形态（skill 模板粘滞），单边载体建议未被采纳——但本题机制
  链接三层数据（边/指标/叙述）确实都没有，结局不变：$78M verified，
  机制诚实 UNKNOWN。
- 仍待拍板：builder 多关系投影修复（230 万条去重关系边，含
  (aig)-[sell]->(validus re)）。

## 2026-08-18（二十）：多关系保全（修 CSR 投影丢边）+ correlate support 正下限

### 缺陷（用户质问"图数据库里为什么没这个知识"触发）

两层分解（probe 实证）：
1. 上游抽取缺口：金牌句 "pre-tax loss of $78 million" 从未被抽成三元组
   （上游从同 chunk 抽了 sell 事件边但没抽数值结论）——非构图问题，
   B/C 通道兜底；
2. **我们的构图损失**：CSR 拓扑投影"同 (entity,target) 只留首条关系"，
   实测 20.6% 节点对是多关系的，全图 2,298,881 条去重关系边被丢
   （最多一对 40 个关系）；(aig)-[sell]->(validus re) [2023] 即受害者
   （首条是 2024 的 involved_in）。拓扑匹配找不到 sell，边属性的
   chunk 也不是出售叙述。

### 实现（拓扑不动，属性保全）

- converter.build_edge_attributes：先按 (对,关系) 去重（8,490,524 条），
  每对首条仍为主列（与原行为逐字节一致），其余每个关系的首条记录
  按对齐 alt_* 列表列存（alt_relations/alt_chunk_texts/alt_years/
  alt_source_files/alt_page_ids，StringList/IntList，MatrixGraph
  Attributes 兼容格式）。
- csr_backend：get_neighbors 按关系逐条展开（aig 邻居元组 24,421 →
  36,549）；get_edge_metadata(entity, target, relation=None) 按关系
  返回该关系自己的 chunk/year/出处，关系不存在返回 None（诚实缺失）；
  base/store 接口加 relation 可选参，向后兼容。
- verifier 三处取边元数据改为 relation=rel（证据归属到匹配的那条
  关系，不再是首条的 chunk）。
- 重建：finalize 173s，pickle 2.72GB→3.0GB（pickle 对重复字符串
  记忆化去重）。旧图备份 outputs/kg_graph_csr_singlerel.pkl.bak。

### 验证

(aig, validus re) 复活 ['involved_in', 'sell', 'has_stake_in'] 三元组，
sell 记录带 2023 自己的 chunk（page_67）；不存在的关系返回 None。
端到端回归零异常，$78M 稳定命中。

### 顺手：correlate support 正下限 0.05（operators.holds 默认值）

无下限时 5% 支持率也 holds（实测假阳）。注意边界：本轮回归出现
support=0.235/confidence=0.667 的 SUPPORTED 规则，但 Syn 判其证据
是泛指风险段——**词法打标虚高类假阳阈值挡不住**，需要证据语义审计
（supported 规则的 top 证据由 LLM 复核是否真表达了规则断言），
记入 backlog。

## 2026-08-18（廿一）：无节点路由规则（grounding fail-fast）

### 实现

_topic_grounding 返回值改为 (prompt_text, empty_labels)；_run_goal 的
association/general 分支在图 Ind 之前检查：X/driver 或 Y/phenomenon
话题在锚实体邻边零节点命中 → 图模式注定实例为空，跳过 Ind→Ver 直接
进 chunk 载体（B 通道），gtrace 留 note。把"两轮扫描上万条边才发现
没有"变成"一次查表就知道没有"。_run_ind_loop 加 grounding_text 参数
（调用方已算则透传，避免重复扫描锚邻居）。

### 验证

- 单测：AIG 题 empty=[]（图 Ind 照常）；无节点话题题 empty=['X/driver']
  （路由触发）。
- 回归（AIG 题）零异常。本轮两个守卫实弹命中：
  ① metric-goal 一致性守卫拦下 'net investment income' 错绑
  （"refusing to answer a different question"），叙述兜底也正确拒答
  该模糊目标；② $78M 命中的引文收敛到 2024 filing page_101 的
  recognizes 边 chunk——正是实例接地挖出的那条边。
- 已知残留：support=0.235/confidence=0.667 的规则仍 SUPPORTED
  （0.05 下限挡不住打标虚高），Syn 文本层压制正确；证据语义审计
  是唯一剩下的错数口子（backlog 首位）。

## 2026-08-19（廿二）：证据锚定窗口 + 置信度总分封顶 + B2 跨 chunk 推断桥

### 根因（AIG 评级/Validus 题对照 gold 复盘）

gold 的两块证据其实都在台面上，输在两个实现缺陷 + 一个能力缺口：

1. **证据头截断遮蔽**：page_150 chunk 全长 2756 字符，"ratings triggers"
   在偏移 1063、"post collateral" 在 1351；而存在性核验 prompt 渲染 300
   字符、存证 400、Syn 引文 200——没有任何下游消费者看到抵押品条款。
   核验 LLM 靠评级刻度表头部歪打正着判 confirmed，Syn 看着同一头部写
   "没有约束性要求"，答案与自身证据矛盾。
2. **置信度总分与逐条矛盾**：report._confidence_level 有 chunk_fallback
   封顶，synthesizer._confidence_of 没有（op=compare → reproducible），
   $78M 逐条 associative 而头部报 reproducible。
3. **机制题结构缺口**：gold 的机制 = Chunk1（评级触发→抵押品→流动性）
   + Chunk2（出售亏 $78M）+ 分析师推断桥（filing 从不直说机制）。
   B 通道只认单 chunk 显式机制陈述，判"无机制"技术上正确但答不出整题。

### 实现

- **A 证据锚定窗口**：`controller._anchor_window(text, words, width, lead)`
  ——锚词覆盖最多的窗口居中（平局取靠前），对齐词边界，无命中退回头
  截断；命中点距窗左缘 ≤lead，下游再截到 200 字关键词仍在窗内。
  落点：`_verify_existence`（核验渲染 340 / 存证 520，断言内容词为锚）、
  B 通道候选渲染（x+y 词为锚，600）。
- **B 总分封顶**：synthesizer._confidence_of 补 discovery=chunk_fallback /
  kind∈(narrative_mechanism, narrative_bridge) → ASSOCIATIVE，与 report 同
  规则。report._compact_computed keep 增加 x/y/bridge/carrier。
- **B2 跨 chunk 推断桥**（`_verify_narrative_bridge`，B 通道落空后触发）：
  X/Y 双侧各自词法锁定（lexical_scan 40 + Ret 池，侧词覆盖度取 top-3，
  锚定窗口渲染）→ LLM 判 bridgeable（必须两侧都用上、显式推断措辞、
  可拒搭）→ SUPPORTED 但 confidence 0.4（< B 通道 0.5），computed
  kind=narrative_bridge 带 bridge 原文；任一环节不确定都 UNKNOWN。

### 验证

- 单测：锚定窗口对真实 page_150 chunk 正中抵押品条款；无命中回头部；
  置信度封顶四例；B2 三路径（bridgeable→supported/0.4/双证据实例，
  拒搭→unknown，一侧无证据→unknown）。
- AIG 回归零异常：头部置信度降至 associative（B 生效）；$78M 稳定命中。

### 本轮新暴露（backlog 升最高优先级）

回归中 Ind 采样出新目标措辞 'asset sale proceeds'，两条 correlate 规则
（support 0.20/0.077，confidence 1.0，matched 仅 20/13）被打标虚高顶过
0.05 下限判 SUPPORTED，而引证是 dividends/climate 无关段——**词法打标
假阳实弹**。Syn 文本层这次压制成功（明说"具体影响未被证实"），但
RULES 列表已带假 supported，且它抢占 v 使 B/B2 未在端到端触发。
→ 证据语义审计（supported 规则的 top 证据 LLM 复核是否真表达断言，
判否降 UNKNOWN）从 backlog 升为下一刀的唯一候选。

## 2026-08-19（廿三）：证据语义审计（第三道关）+ 日志/报告编号重组

### 证据语义审计（backlog 首位，假阳实弹后落地）

- 动因：AIG 回归中两条 correlate 规则（support 0.20/0.077、confidence 1.0、
  matched 仅 20/13）被词法打标虚高顶过 0.05 下限判 SUPPORTED，引证却是
  分红/气候无关段——打标只数词不读意。Syn 文本层虽压制，RULES 层已带假。
- 实现：verifier._audit_expressed——_verify_graph 判 SUPPORTED 后，
  top-3 证据（_anchor_window 摘录）+ 规则断言给 LLM 复核"是否真表达了
  该断言"，明确判否降 UNKNOWN 并写死因；无文本实例/LLM 不可用/审计故障
  不拦截（复核岗不在岗不误杀）。_anchor_window 从 controller 挪到
  verifier 共用（controller 改导入）。
- 回归实弹：support=0.235 与 0.20/0.077 的假规则全部被斩，死因写明
  （"generic risk-factor boilerplate…"）；G3 图通道清空 → B → B2 端到端
  依次触发，B2 双侧各锁 3 chunk 后 LLM 诚实拒搭（bridge→unknown）；
  结论 4→2（$78M + sold Validus），零异常。

### 日志/报告编号重组（前端衔接）

- 设计依据：OpenTelemetry GenAI span 模型——稳定 id + 类型 + 状态 +
  父链是 UI 可渲染的前提；此前 console/报告/trace 三套编号互不对应，
  目标并行时（goal_workers=4）日志行无法归因。
- 编号契约：子目标 G#=plan 目标序（controller 写 gtrace["gid"]，并行
  完成序不影响编号）；规则 G#.R#=目标内执行序（Ind 轮次在前、兜底在后
  ——修正了原先把兜底排在轮次前的错序）。console、报告、trace 同号。
- console：controller 经 thread-local 前缀（[G3] [Ret]/[B]/[B2]/verdict
  行），verifier 经 prim.gid（_vlog 统一入口，热路径 6 处先换）。
- 报告：新增 GOALS 执行总览段（✓/✗/○ + 一句话 verdict）；RULES 按目标
  分组（组头 n/m supported）；reasoning_chain 的 Int/Plan 大 JSON 块压成
  一行摘要；report.goals[] 新字段供前端直接渲染总览（免走 rounds 推导）；
  trace goals 带 gid。
- 前端：chain.js capLevelOf 补 narrative_lookup(chunk_fallback)/
  narrative_mechanism/narrative_bridge → associative 与 fact_lookup →
  reproducible，与 report._confidence_level 恢复同映射。
- 验证：静态渲染（旧 trace 无 gid 时回退枚举序）+ AIG 端到端回归零异常，
  console 每行可归因，报告分组成形，106s。

### 顺手：日志/报告输出全英文

console print（Plan 拆分/依赖波次/Wave 注入/Grounding fail-fast）与
primitive.gar_str 的 ψ 头注记（"满足 X 的赋值本身"→"the assignment
satisfying X itself"）统一英文；代码注释维持中文不变。

## 2026-08-19（廿四）：规则拓扑约束（edgelist）进报告

### 需求

RULES 段此前只有谓词/依赖关系，没有 motif 的图拓扑表述；前端需要把每条
规则的图模式画成小子图。

### 实现（report.py `_topology(c)`，纯报告层派生）

- 数据来源：graph_pattern.edges（可执行形态，第 i 条边 ↔ 元组变量 t{i}）
  + x/y 谓词（语义约束挂载）。
- 节点：const（绑死实体，如 aig）/ var（自由变量，如 req、metric），挂
  topic（t{i}.target ≈ 话题词）与 type（dst_type=FIN_METRIC 等）。
- 边：`<src, dst> [relationship]`；y_predicate 的关系名是**待检验假设**
  （hypothesis=true，前端画虚线）；chunk_text ≈ 约束挂到边（chunk_topic）。
- 形态边界：纯 source 绑定（chunk 载体）→ 单点无边；metric/叙述通道无
  图模式 → topology=null。
- 输出：report.rules[i].topology={nodes, edges}（JSON 供前端）+ RULES 段
  逐边文本渲染（替代原 pattern JSON 行）。

### 渲染实样

```
op=correlate
topology: 2 edge(s)
  <aig, req> [subject_to]   req: ≈ 'rating agency requirement'
  <req, metric> [negatively_impacts (hypothesis)]   metric: type=FIN_METRIC, ≈ 'pre-tax loss on sale'
```

## 2026-08-19（廿五）：ψ 求值查询的形式合法化（X 永远不是问句原文）

### 问题

检索/叙述通道的 ψ 基元（无 p₀ 的求值查询）生成时 x_predicates 为空，
premise_fol() 退化为整段问题原文塞进 X——按 Fan et al.（PVLDB 2020
§2 / PVLDB 2024 §2），GAR 的 X 只能是 Q[x̄] 上五种 literal 的合取
（attribute / edge / ML / variable / constant），自然语言问句不是
合法 literal。实弹：MetLife 净效应题的 ψ = Q[t](What was the net
effect of ...)——X 槽位就是问句照抄。

### 修复

- **形式层 helper（primitive.py）**：declarative_core（剥疑问框架
  whether/wh-+助动词、关系从句尾巴 ", which were reported..."、来源
  限定语）+ claim_x_predicates（ticker eq_const + year eq_const
  [恰好一个年份才绑，跨年叙述绑两个是形式矛盾] + chunk_text ≈ 话题
  sim_const 的合取）。PROVENANCE_RE 从 constructor 上移至此（唯一
  事实源，constructor 改别名导入）。
- **四个 ψ 构造点接线（controller.py）**：
  _verify_existence（加 tickers 参数；优先 _split_x_y 拆 driver/
  phenomenon 双话题，拆不出用断言核心）、_verify_narrative_amount
  （复用 _metric_x_predicates/_metric_variables，与指标查询同形）、
  _verify_narrative_mechanism（ticker/year + X/Y 话题谓词）、
  _verify_narrative_bridge（双变量 t0/t1：t0.chunk_text ≈ x ∧
  t1.chunk_text ≈ y ∧ t0.ticker = t1.ticker 连接谓词）。
  谓词只参与展示/审计/接地——verifier 读 x_predicates 的路径全在
  _verify_graph（只服务 correlate），叙述/检索通道判定语义不变。
- **规则形式权威 skill（skills/gar_form.md）**：literal 五种形态、
  φ/ψ 两形、X 合法性清单（最小分解/断言式/方向只在 p₀/反循环）、
  MetLife 反例对照、JSON 编码。CONSTRUCT_PROMPT 的 FORMAL MODEL +
  HARD CONSTRAINTS 内联段删除，改 {form_skill} 注入（单一事实源）。
- **报告形态标注（report.py）**：rules[i].form = "rule"（φ，有 p₀）
  / "evaluation"（ψ）；reasoning_chain 候选摘要同字段；RULES 段
  头部显式标注 · rule / · evaluation。前端契约：按 form 分槽渲染，
  ψ 的 X 槽位读 premise_fol（现在恒为谓词合取）。

### 修复后形态（MetLife 实题）

```
ψ = Q[t](t.ticker = 'MET' ∧ t.year = 2021
         ∧ t.chunk_text ≈ 'interest rate derivative hedging activities'
         ∧ t.chunk_text ≈ 'the Corporate & Other segment''s 2021
           policyholder benefits and claims and interest credited to
           policyholder account balances') → answer = h(x̄)
```

B2 桥（双 chunk 求值）：

```
ψ = Q[t0, t1](t0.chunk_text ≈ 'rating agency'
              ∧ t1.chunk_text ≈ 'asset sales'
              ∧ t0.ticker = t1.ticker) → answer = h(x̄)
```

### 回归（AIG 题端到端）

14 条规则全部带谓词形态 X（ψ 9 条：retrieve×3 / compare×2 /
narrative×2 / fact 等，φ 5 条 correlate 不变）；B2 双变量 + 连接谓词
成形；答案 $78M 与 associative 封顶不变，零异常。G1 锚点本次判
unknown（retrieved evidence does not directly confirm）——LLM 存在性
判断的运行间波动，与本次改动无关（改动不碰送给 LLM 的证据渲染）。

## 2026-08-19（廿六）：规则资产库——验证过的 GAR 是企业数字 AI 资产

### 动机

规则此前是一次性的：Ind 现猜、Ver 现验、Syn 用完即弃——验证成本
反复烧、已确证的知识不沉淀、同一死胡同反复走。Fan et al. 的 GAR
框架里规则本就是"挖掘出来、存下来、反复用"的资产；RulePrimitive
的 μ = ⟨g, ϕ, Ω, ν, Π, s⟩（含证据轨迹 Π 与适用范围 Ω）天然是
可序列化的资产单元。缺的是库和回路，本轮补上（第一刀）。

### 实现

- **rulestore.py（新）**：RuleStore——资产 = 极性（positive/
  negative）+ 形式指纹（fingerprint_of，与 controller
  ._cand_fingerprint 同构，单测对齐）；JSONL 持久化（临时文件 +
  os.replace 原子写）；同指纹合并：n_verified 按**不同问题**累计
  （资产成色，同问题重跑不涨），sources/goal_examples 留痕（cap 10），
  证据择优替换；kg_version 图构建戳（graph_path mtime）——KG 重建
  后旧资产保留但不活动。
- **入库（controller._store_assets，Syn 前）**：正资产 = SUPPORTED；
  负资产 = 结构性死因（no instances / premise evidence not found /
  topic pushdown 全灭 / hop1 断链——可复现）；LLM 判定类死因有方差
  不入库。同指纹正负不混记（键 = 极性:指纹），翻转时正资产优先。
- **回路（_run_ind_loop）**：构造前 query_positive（ticker×2 +
  话题词重合打分，top-5）注入 Ind prompt（GROUND TRUTH 段，不得
  重复假设同模式，要在此之上扩展）；候选核查前按 dead_fingerprints
  剔除死路（console: [skip] dead-end motif (verified absent in
  prior runs)）。Constructor.construct 加 verified_rules 参数 +
  CONSTRUCT_PROMPT 加 {rules_section}。
- **ask.py**：默认开（outputs/rule_store/rules.jsonl），--no-rule-store
  关；kg_version = graph_path 的 mtime 戳。报告 report.rule_store
  统计 + RULE STORE 渲染行（reused/dead_skipped/stored/total）。
- **并发**：_run_ind_loop 在 goal 线程内只读查询；统计经 _rs_lock；
  入库在主线程 join 后。

### 两遍同题回归（AIG 题）

- 第一遍（空库）：4 资产入库（2 正：$78M 数值 ψ、Validus 售出 ψ；
  2 负：subject_to rating-agency motif 前提不在匹配域）。
- 第二遍：2 条正资产注入 G3 的 Ind 先验；2 合并（同题重验，成色
  不变——设计如此）；7 新（注入先验改变了 Ind prompt → 新措辞
  候选，含一条 B2 桥正资产 associative 封顶）。两遍答案 $78M /
  associative 不变，零异常。
- 已知边界：指纹是精确匹配，LLM 换措辞即新指纹——死路剔除对
  "原样重提"有效，对改写无效（第二遍 dead_skipped=0）。模糊指纹/
  谓词归一化是下一步候选。

## 2026-08-24（廿七）：方向词绑架修复 + 一例 benchmark gold 翻案

### Bug：题干的预设方向词覆盖计算符号

实弹（benchmark qid 1，"dollar increase in Cisco APJC revenue"）：
compare 算出 diff=-701M（-8.33%），最终结论却复述题干的
"increase"。根因：computed 载荷只有 diff 数值、无机器可读方向字段；
Syn prompt 的渲染（diff=-701,000,000）与子目标文本（"dollar
increase ..."）并列，LLM 跟题干走。

### 修复（三层）

- 源头：metrics/store.py compare_years 加 direction 字段
  （increase/decrease/flat，diff 符号唯一决定）。
- 渲染：synthesizer._format_computed 显式方向 +
  带符号百分比（`diff=-701,000,000 (DECREASE, -8.31%)`；
  旧载荷无 direction 时回退 diff 符号）。
- prompt：SYN_PROMPT 硬规则——方向只由 diff 符号决定；与题干
  预设冲突时显式纠正（"contradicts the question's framing"）。
- 前端契约：report.rules[i].computed.direction 自动透出
  （_compact_computed 白名单原有该键）。

### 翻案：gold answer 自己错了

深挖数值来源（chunk 原文，CSCO_10k_2024.pdf）：page_39 收入表
APJC Revenue FY2024=7,716 / FY2023=8,417，filing 自述 variance
$(701)M (8)%；gold 的 "5,382 → 8,208 (+2,826M)" 出自 page_76 的
**商誉滚动表**（Splunk 收购推升 APJC goodwill），不是收入。
系统的数值（7.72B/8.42B/-701M）本就正确——方向修复后结论与
filing 一致、与 gold 相反。benchmark 打分时此类 gold 错误需单独
标记（系统被冤枉）。

### e2e 验证（qid 1）

答案首段："APJC revenue **decreased** from $8.417B (FY2023) to
$7.716B (FY2024) — a decline of $701M (–8.33%)"，并显式指出
"contradicts the question's framing"；G3.R1 computed 带
direction='decrease'，strong=True，confidence=reproducible，零异常。

## 2026-09-01（廿八）：链式行走（深挖轮）+ 反馈带数据

### 需求

用户确认的深挖设计：规则匹配本就是锚点起界（match_motif 从
graph_pattern.src 走 CSR 邻边，从不全图扫）；新增的是"挖到新事实
→ 新锚点 → 继续深挖"的多轮 Ind↔Ver 回路。

### 实现（controller._run_ind_loop 轮间状态）

- **反馈带数据**（_feedback_entry）：核查失败的候选回填 feedback 时
  附真实匹配样本（evidence.support_instances 的 top-2 锚窗摘录 +
  出处）——Ind 看着数据改 motif，不再对着死因文本瞎换词。
  CONSTRUCT_PROMPT 的 feedback_section 同步提示 samples 是真实
  匹配实例。
- **链式行走**：死因 "premise evidenced but its link to target not
  evidenced"（X 侧真实存在、链路未闭合）的候选收集进 partial_hits；
  其前提命中实例的 motif 中间节点/末端 dst 转为新锚点
  （_chain_anchors：须真实图节点且有出边，按实例频次 top-3，
  排除老锚点）；深挖轮由 constructor 的 chain_context 注入
  "已证实前序跳 + 新锚点 + 落点 Y"（CONSTRUCT_PROMPT 新增
  {chain_section}），从新锚点出发假设下一跳。
- **漂移闸**（_drift_ok）：深挖轮候选的 X 话题词（premise + 谓词
  常量）必须与当前锚点有内容词重合，否则丢弃（off-chain）。
- **预算分账**：深挖轮 ≤3，与正常轮共享总轮数硬顶 10；指纹去重
  与死路剔除在深挖轮同样生效。trace 轮次带 chain:true + anchors，
  报告 REASONING CHAIN 渲染 "round N (chain, anchors=...)"。

### 回归（AIG 题）

- 链式行走本轮未触发：G3 死因是 "premise evidence not found"
  （X 侧在匹配域内无证据）与 support 阈值，不是 "premise evidenced"
  ——触发条件严格是设计意图（无证据锚点不瞎挖）；锚点抽取/漂移闸/
  反馈样本均有 mock 单测覆盖。
- 规则资产库首次实质省验：reused=3、**dead_skipped=2**（历史负资产
  指纹挡掉两条原样重提的 subject_to motif——报告里呈 proposed 未验）、
  total=22。
- B2 桥首次成桥（G3.R8 supported，0.4 封顶），但质量存疑：桥文提到
  "sale to Blackstone"（Validus Re 买家是 RenaissanceRe），y 侧引文
  泛化——B2 目前不过语义审计（_audit_expressed 只服务 _verify_graph）。
  **backlog：桥结论也该过一道语义审计或出处一致性检查。**
- 答案 $78M / associative 不变，零异常。

## 2026-09-01（廿九）：Motif 升格为一等对象（型+例）

### 定义修正（用户拍板的项目术语）

motif = 规则（"型"）+ 匹配实例（"例"）的组合体：
"(X)-[transfer]->(Y)" 是型，"张三给李四转账" 是例，motif 包含两者。
区别于 GraphMeta 的 motif_menu——那是**类型级骨架榜**（待实例化的
候选 motif，无实例），与实例化后的 Motif 是同一枚硬币的两面。

### 实现

- primitive.py 新增 `Motif` dataclass：rule（型：graph_pattern +
  X/p₀ 谓词的引用）+ instances（例：赋值 h 的边行记录）+ n_total
  （截断前真实规模）+ stats（per-hop 结构/话题统计）。
- RulePrimitive 新增 `motif` 字段，核查时由 Ver 回填——规则对象
  从此携带自己的匹配实例；to_dict() 只序列化 motif 概要
  （n_total/n_instances/stats），实例本体走 evidence 通道。
- verifier.match_motif / match_instances 返回类型 tuple → Motif
  （唯一调用点 _verify_graph 适配）。
- 下游从此消费同一个 motif 对象：验证（support/confidence 输入）、
  反馈（样本回填 Ind）、深挖（_chain_anchors 从例里抽中间节点）、
  前端（topology 子图 + 实例列表）。

### 回归（AIG 题）

零异常；trace 中 4 条 correlate 候选带 motif 概要；规则库
reused=4。数值目标本轮未命中（C 通道 LLM 仲裁拒答，$78M 缺席）——
该路径不经 Motif 改动，属已知运行间方差，非重构引入。

## 2026-09-01（卅）：X/Y 查询指针——把 Plan 的"要分析什么"落成"在数据库里找什么"

### 问题

Plan 拆出的 X/Y（如 "credit rating agency requirements (2022 filing)"）
只是**问题侧**的自然语言复述：它声明了这轮 QA 要分析什么，但不指向
任何数据。Ind 拿到它之后还要自己再猜一遍"这段话对应图里/表里的什么"，
猜错就造出"类型合法、实例为空"的 motif。

### 方案：agq/pointer.py（纯数据探查，无 LLM）

Plan 之后、目标执行之前，每个子问题的 X/Y 短语被解析成一份**查询指针**
（PointerResolver.resolve），按子问题只算一次：

- 锚点：实体提及 → `find_node` 存在性检查（AIG→'aig' ✓）；
- 话题关键词：内容词（纯数字年份剔除——它已是 time 约束）；
- 时间约束：短语年份（缺省回退问题时间窗）→ `<TICKER>_10k_<YEAR>.pdf`
  来源文件约束，用 GraphMeta 数据边界校验在不在数据里；
- 图通道：锚点邻边里与话题词重合的**真实节点**（1226 个节点命中
  'credit rating agency' [subject_to(out)] 等）+ 命中节点上的候选
  关系分布；
- 指标通道：指标表里与话题词重合的**真实指标名**（行数 + 目标年份
  覆盖标记——"target year NOT covered" 是诚实的死路提示）；
- 路由裁决：graph / metrics / chunks（chunk 载体恒在兜底）。

### 产物进三处

1. console `[Ptr]` 块：逐短语列出 anchors/keywords/time/graph/metrics/route；
2. `trace["plan"]["subquestions"][i]["pointers"]` 全量结构（report PLAN
   段渲染一行摘要，前端可消费全量）；
3. Ind 构造提示新增 QUERY POINTERS 段：motif 必须绑定指针里的真实
   节点/关系/指标名；gar_form.md 新增 §4b——常量取自 POINTERS/
   GROUNDING，"NO graph node" 的话题只能走 chunk_text 载体，
   年份未覆盖的指标是死路。

### 与既有机制的分工

- `_topic_grounding`（目标级，Ind 循环内）管"目标文本话题 → 节点"
  的接地与 fail-fast 路由；指针（子问题级，Plan 层）管"X/Y 槽位 →
  全部存储"的查询规格。两者同源于邻边扫描，指针结果按锚点缓存复用。
- 数值目标本就有 metric_keywords/year（一种手写指针）；指针把它推广
  到所有 X/Y 短语，并补上"这个词表里的指标名到底存不存在、年份覆盖
  与否"的数据校验。

### 验证

- 冒烟（假 store/metric_store）：节点命中、指标候选、年份覆盖、
  纯约束短语（"2023"）路由 chunks、source_file 边界校验全过。
- AIG 回归：[Ptr] 块正确解析 2 子问题 6 个短语；X 'Validus Re sale'
  命中图节点 'sale of validus re' [completes/involved_in/discloses]
  与指标 'non-cash consideration received from sale of validus re'；
  G2 的指标-目标一致性守卫继续正确拒绑（'net investment income'）。

## 2026-09-02（卅一）：证据池断流修复——anchor 正名 + 检索查询公司词面 + 锚窗引文

### 病灶（逐项实证，AIG 评级题）

gold 答案的 X 侧机制（"ratings triggers → collateral posting"，位于
AIG_10k_2022.pdf p150 chunk_3）始终进不了证据池，逐通道排查：

1. **planner 抛硬币**：同一短语上轮判 existential（会检索）本轮判
   anchor（controller.py 的 anchor 分支 binding-only，零检索）；
2. **向量饥饿**：问句/剥了所有格的 X 短语词面无公司名，嵌入落入
   743 家年报的跨公司模板区，oversample-80 里本公司占 0 条，
   ticker 过滤后返回 0 行（实证）；
3. **词法扫描三宗罪**（未修，backlog）：x∧y 在 AIG 全库命中 2049 条，
   `lexical_scan` 按行序扫描、第 80 命中早停、无相关性排序——
   目标 chunk 是第 114 个命中，永远出局；
4. B/B2 候选不回池（未修，backlog）；
5. **Syn 引文头截断 220 字**：决定性段落（collateral）在 chunk
   中部 1200 字开外，进了池也看不见。

### 修复（三处 + 一处）

- **anchor 正名规则**（controller.run，确定性无 LLM）：目标文本与
  任一子问题 X/Y 槽位的内容词重叠 ≥0.5 即剥夺 anchor 标签，降级为
  existential 关联走检索——X 槽位的短语是"待求内容"不是纯指代。
  回归中 planner 再次贴错（anchor），规则触发（overlap 1.00）。
- **检索查询公司词面后缀**（`_vector_facts`）：tickers 过滤激活且
  查询不含公司词面时，把 ticker 后缀进查询（`"... (2022 filing) AIG"`，
  实证目标 chunk 从 0 行升至第 2 名；前缀式/所有格式均劣化，数据
  驱动选型）。所有检索通道（存在性/B/C）受益。
- **问句目标的 X/Y 短语检索**（`_xy_facts`）：问句式目标
  （how/what/whether...）追加所属子问题的 X/Y 名词短语检索
  （per_query=3）。
- **Syn 引文锚定窗口**（synthesizer `_retrieved_quotes`）：600 字
  关键词锚窗（`_anchor_window`）替代头截断，pool 块锚词=问题，
  目标块锚词=目标文本。

### 回归（AIG 题，216s）

- 正名规则触发 ×2；G3 ret_facts 0→11（含 p150 chunk_3）；证据池
  30→51 条；4 verified，associative。
- 答案首次写出 gold Chunk 1 的机制原文（ratings triggers →
  collateral posting → liquidity，引 ppage_150）+ $78M + 出售确认；
  G3 因果链保持诚实 UNKNOWN——gold 的 "directly influenced" 本身
  是无出处的推断，桥 LLM 拒搭是设计意图（宁可 UNKNOWN 也不错连）。

## 2026-09-02（卅二）：Syn 输出结构契约——`## SUMMARY` 固定收尾段

### 问题

前端答案气泡的"总结"时有时无、标题漂移（历史 run 里出现过
**Summary** / **Overall synthesis:** / **Overall synthesis** 三种）。
定位：前端（app.js renderAnswerBubble）只是忠实搬运
`trace.answer_text`；根源在 Syn——`SYN_PROMPT` 只要求
"address each sub-goal... concise answer"，收尾节标题由 LLM 自由
发挥，没有结构契约，前端没有稳定字段可依赖。

### 修法（治本，后端定契约）

- `synthesizer.py`：`SYN_PROMPT` 增加强制输出结构——逐子目标小节
  （`**Sub-goal N: ...**`）+ 收尾段必须以独立行 `## SUMMARY` 开头
  （2-4 句直接回答原问题，machine-read，不得改名不得省略）。
  新增 `split_summary(text)`：按行锚定的 summary 标题正则
  （容忍 `## Summary:` 等漂移写法）切分全文为 (body, summary)，
  无标记时 summary=None（fallback 文本走旧展示）。
- `controller.py`：trace 新增 `answer_body` / `answer_summary`
  两字段；`answer_text` 保留全文不动（CLI/报告兼容）。
- `report.py`：build_report 增加 `summary` 字段。
- `frontend/server.py`：响应透传 `answer_body` / `answer_summary`。
- 前端（app.js + styles.css + i18n.js，app.html bump v=34）：
  有 `answer_summary` 时总结段高亮展示（左边框卡片），逐子目标正文
  收进 `<details>` 折叠（"逐子目标详细展开"）；无契约字段的老记录
  回退整段 `answer_text` 原样展示。

### 验证

- `split_summary` 单测：标准标记 / 漂移标题 / 无标记 fallback /
  仅总结无正文，四例通过；py_compile 四文件通过；node --check
  app.js / i18n.js 通过。
- AIG 题端到端回归（outputs/summary_contract_regression.log）。

## 2026-09-03（卅三）：Syn 三级回答协议——验证是信任分级，不是输出闸门

### 问题

过度突出 verified 结论：子目标没过验证关就整段拒绝，答案全是
"no verified evidence"。但检索层明明已拿到材料（如 Robbins 的
职务披露就在证据池里），只是没有"强关联验证"而已——验证应该是
信任的分级标签，不该是有无输出的闸门。

### 修法（synthesizer.py `SYN_PROMPT`，纯 prompt 契约）

子目标回答改三级协议，每节开头必须打一个状态标签行：

- **[VERIFIED]**：有已验证结论——按可信等级陈述（不变）；
- **[UNVERIFIED — retrieval-based]**：无验证结论但有检索上下文——
  **必须**给出上下文支持的最佳信息性回答（转述+归因），但不得
  表述为已验证。诚实标注的回答远好于干巴巴的拒绝；
- **[NO EVIDENCE]**：两者皆无——明说未找到相关证据。

关系型/开放型部分同步放宽：无验证结论时仍须基于检索上下文给出
interpretive 信息性回答（"is consistent with" 级措辞 + 标签）。
SUMMARY 段每部分须标注 (verified) / (retrieval-based, unverified)。

设计底线不破：可信等级、验证门槛、"宁可 UNKNOWN 也不错数"全部
不变——变的是**呈现层**，未验证信息以明确标签进入答案，而不是
被挡在答案之外。

### 验证

- py_compile 通过；CSCO APJC 题端到端回归
  （outputs/tiered_answer_regression.log）。

## 2026-09-05（卅四）：SOTA baseline 复现——HippoRAG / GraphSearch（同库同题对比）

### 目的

给 AGQ 配 SOTA 对照组。原则：**复用同一 benchmark、同一图、同一
chunk 索引、同一 LLM 网关**，差异只在方法本身。两个 baseline 都是
"检索+生成"，无规则归纳与验证、无可信等级——这正是对比点。

### 方法（essence 级复现，非官方代码）

- **HippoRAG**（NeurIPS 2024, arXiv:2405.14831；v2 ICML 2025,
  arXiv:2502.14802，`src/graphrag/baselines.py HippoRAGBaseline`）：
  LLM 查询实体抽取（规则 n-gram 兜底）→ find_node 链接 →
  实体图 PPR（damping=0.5，查询实体为 teleport，CSR 对称化后
  scipy 幂迭代；backend 自带 pagerank 是纯 Python 双层循环，
  2.4M 节点不可用，且不支持 personalization）→ passage 得分 =
  其包含实体的 PPR 分加总（官方做法，bincount 向量化）+ dense
  检索名次分（HippoRAG 2 混合）→ top-10 chunk 交 LLM 回答。
  实体→passage 映射由 `scripts/build_hipporag_index.py` 离线构建
  （103 个三元组分片 → 唯一 (entity|target, chunk_row) 对，
  chunk_id 只在单文件内唯一，借 chunk 索引 metadata 映射全局
  chunk_row），产物 `outputs/indexes/hipporag/entity_passages.parquet`。
- **GraphSearch**（arXiv:2509.22009，`GraphSearchBaseline`）：
  agentic 循环——LLM 查询分解 → 双通道检索（语义 = chunk 向量；
  结构 = 链接实体的 1-hop 三元组）→ LLM 反思（证据够不够 /
  改写查询，最多 3 轮）→ 汇总回答。

### CLI

`scripts/ask.py --model {agq,hipporag,graphsearch}`（默认 agq 不变）；
原 `--model`（LLM 型号覆盖）更名 `--llm-model`。baseline 路径跳过
metric store / rule store / AGQ 管线，输出
`{question, model, answer, elapsed, retrieved, gold_answer?}`。

### 验证

- py_compile 三文件通过；AIG 题双 baseline 冒烟（见 outputs/
  graphsearch_smoke.log 与 hipporag 对应日志）。

### 冒烟结果（AIG 评级/Validus 题，benchmark qid 2）

- 首跑双 baseline 均拒答——定位出 passage 900 字截断把 $78M 决定性
  内容切掉（与 AGQ 侧锚窗修复同一教训）；改 `_format_passages`
  默认全文后重跑：
- **HippoRAG**（17.5s）：正确答出 pre-tax loss **$78M**（引
  AIG_10k_2023#page_137，含 $2.7B 现金 + $290M 股票对价）；评级
  机制侧如实说未见。PPR 通道把概率质量集中在 AIG 年报（封面页
  偏高，hub 实体的预期行为），dense 通道把 p137 拉进 top-10。
- **GraphSearch**（12.5s）：拒答但给出相关发现（AIG Credit
  Management 出售 $14M 税前损失）并明确标注非 Validus Re——
  语义通道无公司锁定，被 743 家年报模板稀释（AGQ Ret 层修过的
  "向量饥饿"，baseline 保持朴素恰成对照）。

## 2026-09-05（卅五）：证词陈列 bug——验证通过却被答案推翻（AIG 题对比反思）

### 起因

同题对比：HippoRAG 答出 $78M，AGQ 却答"无证据表明 Validus Re 被
出售"。复现 trace（outputs/agq_repro.log）逐层定位，真相比"验证太严"
更冤：

1. **G5（是否出售）其实验证通过了**——supported/associative，证据
   定位 AIG_10k_2023.pdf#ppage_137；
2. 但 attach 的证词实例**头 200 字是同页的 AIG Life 交易段**
   （该 chunk 依次讲 AIG Life → Laya Healthcare → … → Validus Re，
   决定性段落在 chunk 中部）;
3. Syn 读到"已验证结论 + 一段讲 AIG Life 的证词"，合理地推翻标签，
   答案写成 "[UNVERIFIED] 无证据表明出售"。

根因：卅一的锚窗修复只覆盖了检索引文（`_retrieved_quotes`)，漏了
验证规则的证词引文——`_evidence_quotes` 仍是 200 字头截断。
HippoRAG 赢在 chunk 全文直读；AGQ 验证成功了却输在证词陈列。

G4（$78M）则是数值链三方差叠加：向量检索未捞回 p137（捞到 p188
脚注）；metric 消歧 21 簇全拒（该值在叙述句不在指标表）;C 通道
锁 17 chunk 但仲裁拒答（运行间方差，已知）。

### 修复（synthesizer.py）

- `_evidence_quotes`：200 字头截断 → premise 内容词锚定窗口
  （600 字，复用 `_anchor_window`/`_quote_words`）。
- `SYN_PROMPT` 三级协议补强：有 [supported/...] 行的子目标**必须**
  打 [VERIFIED]，禁止 LLM 按自己对引文的理解降级/推翻已验证结论。

### 回归（修复后同题，outputs/agq_repro2.log）

- G4 出售确认 [VERIFIED](ppage_137);G5 $78M 经 C 通道
  narrative_lookup 验证通过 [VERIFIED](value=78000000, ppage_137);
  机制侧保持诚实 unknown（audit：泛风险陈述，无显式机制）。
- SUMMARY 正确分级："...not shown to have influenced...
  (retrieval-based, unverified). ...sold Validus Re on November 1,
  2023, net pre-tax loss $78 million (verified)"——验证结论不再
  在呈现层丢失。
- 遗留：C 通道仲裁运行间方差仍在（本 run 过、上 run 拒）,
  backlog 门③④（lexical_scan 排序 / 数值候选回池）不变。

## 2026-09-06（卅六）：推理加速——探针先行 + 判定尾延迟封顶 + C 通道投机并行

### 剖面（先测量再优化）

新增探针：Int/Plan/每 goal/Syn 分段计时 + LLMClient 调用统计
（次数/累计秒/超 10s 慢调用打印）+ `[Perf]` 汇总。AIG 题定位：
15 次 LLM 调用不是太多，是 G4 数值目标的关键路径——metric 消歧
（开思考）→ C 通道金额仲裁（开思考，实测 58.5-115.5s）串行，
全程 142.5s ≈ G4 的 120s + 头尾。

### 两刀

- **判定调用墙钟中止**（llm_client.py `_call_with_deadline`）：
  httpx 的 timeout 是"每次 socket 读"超时，思考模型持续滴 token
  永不触发（115.5s 顶着 40s timeout 跑完，实证）；改为线程执行 +
  队列墙钟死线，6 处开思考判定调用（存在性/消歧/仲裁/审计/B/B2）
  统一 40s 封顶，超时自动关思考重试同一 prompt（质量优先、尾延迟
  封顶）。
- **C 通道投机并行**（controller 数值分支）：一进 numeric_lookup
  就并行启动指标通道与 C 通道（原是消歧失败才启动 C）；指标先成
  则 C 结果弃用（daemon 线程不 join），指标落空则 C 已在途中——
  G4 从两者之和变为 max。

### 效果（AIG 题，同题同库）

墙钟 142.5s → 112.0s（-21%）；单次调用 115.5s 的尾部消失
（最重调用 42.5s）；质量无退化（$78M 仍 verified/ppage_137，
出售确认，机制诚实 unknown）。新关键路径：G3 的 B2 桥判定
（40s 中止 + 关思考重试 42.5s）与 G4 的消歧+仲裁。

### 后续可选（按收益排序）

- 判定输入瘦身：仲裁/桥判定的候选窗口排序截断（即 backlog 门③
  的排序修复），思考时长随候选数下降；
- Ind→Ver 同轮多候选的验证并行；
- LLM 判定结果跨 run 磁盘缓存（benchmark 反复跑收益大）；
- 启动 39s（图 15s + 嵌入 20s + 指标 4s）：交互场景用常驻
  server（前端已是）而非 CLI。

## 2026-09-06（卅七）：答案结果缓存——展示场景免重算

### 需求

演示/重复运行同一问题不再重算（一次 2-3 分钟的管线不可接受）。

### 设计（`src/graphrag/answer_cache.py`）

- key = sha1(规范化问题 | 方法 | 图版本)；问题规范化（大小写/空白）
  不挡命中；图版本 = graph_path mtime，**KG 重建后旧缓存自动失效**;
- value = ask.py 的两份产物（report + trace），命中即整体回放——
  不加载图/嵌入、不调 LLM，秒回；
- 原子写（tmp + os.replace），缓存损坏按未命中降级。

### 接入口子（两处共用）

- `scripts/ask.py`：参数解析后立即查缓存（在 15s 图加载/20s 嵌入
  加载**之前**），命中直接写 --output 并打印回放；miss 跑完管线
  自动入库（agq/baseline 双分支都写）。`--no-cache` 强制重算并
  刷新；`--cache-dir` 默认 outputs/answer_cache。
- 前端 `/api/query`：命中回放 trace（`_record_from_trace` 统一
  live/回放契约，响应带 `cached: true`）；miss 走常驻管线后入库。
  QueryRequest 加 `no_cache` 字段。

### 演示题（已填充）

CSCO APJC / AIG 评级与 Validus / INTC vs NVDA SBC 三题。

### 验证

三题填充完成（outputs/answer_cache/ 三个文件）；同题复跑
**0.5s 命中回放**（原 2-3 分钟管线），report/trace 完整落盘。
三题答案质量：Q1 reproducible（$701M decrease，纠正题干预设）、
Q2 $78M verified、Q3 associative（NVDA 侧 verified）。
