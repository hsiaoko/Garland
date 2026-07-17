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

## 当前状态

- 代码骨架和核心功能已基本完成；
- `run_qa.py` 需要配置 LLM API（OpenAI / vLLM / Ollama 等）才能生成答案；
- `MatrixGraphBackend` 还未实现，后续可对接 `third_party/MatrixGraph` 做 GPU 加速图计算。