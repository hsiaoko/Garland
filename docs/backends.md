# 图后端

## 后端抽象

所有图后端都实现 `GraphBackend` 接口（`src/graphrag/kg/backends/base.py`），包括：

- 图管理：`add_triplet`、`get_neighbors`、`multi_hop_neighbors`、`save`、`load`、`stats`
- 拓扑计算：`bfs`、`pagerank`、`wcc`、`subgraph_pattern_match`
- 外部导出：`export_for_external`

`KGStore`（`src/graphrag/kg/store.py`）是统一入口，底层通过 `backend` 参数切换。

## 后端类型

### NetworkXBackend

- 路径：`src/graphrag/kg/backends/networkx_backend.py`
- 用途：本地验证、动态增删、调试
- 特点：纯 Python，无需编译，支持多重图
- 已实现功能：
  - `add_triplet`：添加三元组到 `MultiDiGraph`
  - `get_neighbors`：按方向和关系过滤邻居
  - `multi_hop_neighbors`：BFS 收集多跳路径
  - `bfs` / `pagerank` / `wcc`：基于 NetworkX 的拓扑计算
  - `subgraph_pattern_match`：按关系链 DFS 枚举
  - `save` / `load`：pickle 持久化
  - `export_for_external`：导出 edgelist / GEXF
- 状态：已实现

### MatrixGraphBackend

- 路径：`src/graphrag/kg/backends/matrixgraph_backend.py`
- 用途：大规模/加速拓扑计算
- 特点：
  - 内部维护 `ImmutableCSR + Attributes`，支持本地遍历；
  - 需要高性能时导出 CSR 给 `third_party/MatrixGraph`；
  - 调用其 GPU/CPU 算法二进制（BFS、PageRank、WCC、子图同构等）。
- 状态：接口占位，待实现

## 切换后端

在 `config/default.yaml` 中修改：

```yaml
kg:
  backend: "networkx"  # 或 "matrixgraph"
```

## 未来扩展

如果要接入 Neo4j、RDFlib 等其他图引擎，只需新增一个 `GraphBackend` 实现并在配置中切换。
