# 图后端

## 后端抽象

所有图后端都实现 `GraphBackend` 接口（`src/graphrag/kg/backends/base.py`），包括：

- 图管理：`add_triplet`、`get_neighbors`、`multi_hop_neighbors`、`has_node`、`find_node`、`get_edge_metadata`、`save`、`load`、`stats`
- 拓扑计算：`bfs`、`pagerank`、`wcc`、`subgraph_pattern_match`
- 外部导出：`export_for_external`

`KGStore`（`src/graphrag/kg/store.py`）是统一入口，底层通过 `backend` 参数切换。

## 后端类型

### CSRBackend

- 路径：`src/graphrag/kg/backends/csr_backend.py`
- 用途：项目默认后端，基于 `ImmutableCSR + Attributes` 的纯 Python 实现
- 特点：
  - 不依赖 NetworkX，也不强制要求编译 MatrixGraph；
  - 所有三元组在建图时先缓冲，`finalize()` 后统一生成 CSR 和列式属性表；
  - 邻居查询、多跳扩展、BFS、PageRank、WCC、模式匹配都直接基于 CSR 数组实现；
  - 图数据只存一份，便于后续无缝导出给 `third_party/MatrixGraph` 做 GPU 加速。
- 已实现功能：
  - `add_triplet` / `finalize`：缓冲并构建 CSR
  - `get_neighbors` / `multi_hop_neighbors`：基于 CSR 出/入边遍历
  - `has_node` / `find_node` / `get_edge_metadata`：节点与边属性查询
  - `bfs` / `pagerank` / `wcc` / `subgraph_pattern_match`：纯 Python/NumPy 拓扑计算
  - `save` / `load`：pickle 持久化 CSR、Attributes 和 ID 映射
  - `export_for_external`：导出 edgelist 或 MatrixGraph 二进制格式
- 状态：已实现，默认启用

### MatrixGraphBackend

- 路径：`src/graphrag/kg/backends/matrixgraph_backend.py`
- 用途：对接 `third_party/MatrixGraph` 做大规模/加速拓扑计算
- 特点：
  - 继承 `CSRBackend`，复用其建图、本地遍历、BFS（MatrixGraph BFS 内核当前有 bug，暂时回退到 Python）等能力；
  - `WCC` 和 `PageRank` 在 MatrixGraph 编译完成后调用 GPU 二进制；
  - 已修补 MatrixGraph WCC 内核，使其在有向图上也能正确计算弱连通分量；
  - 新增 `expand()` 方法：输入种子实体名，调用 `graphrag_expand_exec` 做 k-hop 出边扩展，返回可直接映射到 `edge_attributes` 的三元组列表；
  - 通过 `MatrixGraphRunner`（`src/graphrag/kg/matrixgraph_runner.py`）完成 CSR 导出、子进程调用、结果读回；
  - 若 MatrixGraph 未编译或运行失败，自动回退到 Python CSR 实现。
- 依赖：
  - 必须先编译 `third_party/MatrixGraph`，生成 `graphrag_wcc_exec`、`graphrag_bfs_exec`、`graphrag_pagerank_exec`、`graphrag_expand_exec`；
  - 编译命令：`python scripts/build_matrixgraph.py`。
- 状态：已实现；WCC/PageRank/expand 可用，BFS 暂用 Python 回退

## 切换后端

在 `config/default.yaml` 中修改：

```yaml
kg:
  backend: "csr"         # 纯 Python 后端
  # backend: "matrixgraph"  # GPU 加速 WCC/PageRank
  matrixgraph_root: "third_party/MatrixGraph"
  matrixgraph_binary_dir: ""  # 空表示使用 <matrixgraph_root>/bin
  use_matrixgraph: true
```

## 未来扩展

如果要接入 Neo4j、RDFlib 等其他图引擎，只需新增一个 `GraphBackend` 实现并在配置中切换。
