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
