# MatrixGraph 在 GraphRAG 中的输入输出约定

本文档定义 `MatrixGraphBackend` / `MatrixGraphRunner` 与 `third_party/MatrixGraph` 之间的数据契约。

## 1. 输入：CSR + Attributes

### 1.1 CSR（ImmutableCSR）

图拓扑使用 `ImmutableCSR`（`src/graphrag/kg/formats/immutable_csr.py`）表示，并写出为 MatrixGraph 二进制目录：

```text
<csr_dir>/
  meta.yaml
  graphs/0.bin
  label/0.bin
```

其中 `graphs/0.bin` 的字段顺序与 `third_party/MatrixGraph/core/data_structures/immutable_csr.cu` 中 `ImmutableCSR::Write()` 完全一致：

| 字段 | 长度 | 类型 | 说明 |
|------|------|------|------|
| globalid_by_localid | num_vertices | uint32 | local id → global id |
| indegree | num_vertices | uint32 | 入度 |
| outdegree | num_vertices | uint32 | 出度 |
| in_offset | num_vertices + 1 | uint32 | 入边 CSR offset |
| out_offset | num_vertices + 1 | uint32 | 出边 CSR offset |
| incoming_edges | num_incoming_edges | uint32 | 入边邻居 local id |
| outgoing_edges | num_outgoing_edges | uint32 | 出边邻居 local id |
| edges_globalid_by_localid | max_vid + 1 | uint32 | （MatrixGraph 保留字段） |
| localid_by_globalid | max_vid + 1 | uint32 | global id → local id |

> 注：我们的 `ImmutableCSR.EDGE_INDEX_DTYPE` 为 `uint32`，与 MatrixGraph `EdgeIndex = uint32_t` 一致。

### 1.2 Attributes

节点/边属性使用 `Attributes`（`src/graphrag/kg/formats/attributes.py`）以列式存储。在 GraphRAG 流程中：

- **节点属性**（`node_attributes`）：每个节点一行，目前包含 `entity_name`、`entity_type` 等；
- **边属性**（`edge_attributes`）：每条边一行，与 `CSR.outgoing_edges` 严格按 **边 index** 对齐，包含：
  - `relationship`：关系字符串
  - `src_global_id`、`dst_global_id`：源/目标 global id
  - `chunk_text`：原始文本片段
  - `source_file`、`page_id`、`chunk_id`、`year`、`ticker`：来源元数据

**关键约定**：`edge_attributes` 的第 `i` 行对应 `CSR.outgoing_edges[i]` 这条有向边。因此 MatrixGraph 侧只需要返回 **边 index**，Python 端即可直接查表得到完整三元组和上下文。

## 2. MatrixGraph 算子与输出

我们为 MatrixGraph 新增/修补了以下 wrapper app，每个 app 都遵循“返回边 index 或顶点级数组”的原则，避免在 C++ 侧反查字符串。

### 2.1 graphrag_expand_exec（GraphRAG 检索算子）

**功能**：给定一组种子顶点 local id，做 k-hop 出边扩展，返回扩展到的所有边的 index。

**CLI**：

```bash
graphrag_expand_exec \
  -g <csr_dir>/ \
  -s <seeds.txt> \
  -o <output_dir>/ \
  -k 2 \
  -max_degree 10
```

- `-g`：CSR 目录（必须以 `/` 结尾）
- `-s`：种子文件，每行一个 local vertex id
- `-k`：最大跳数
- `-max_degree`：每层每个顶点最多扩展多少条出边；`0` 表示不限制

**输出**：

```text
<output_dir>/
  expanded_edges.bin    # uint32 数组，每个元素是 CSR outgoing_edges 的下标
  reached_vertices.bin  # uint32 数组，到达的局部顶点 id
  expand_summary.txt    # 文本统计
```

**Python 映射**：

```python
edge_indices = runner.run_expand(csr, seeds=[0], k=2, max_degree=10)["edge_indices"]
for eidx in edge_indices:
    rel = edge_attributes.get_string("relationship", eidx)
    src = edge_attributes.get_int("src_global_id", eidx)
    dst = edge_attributes.get_int("dst_global_id", eidx)
    text = edge_attributes.get_string("chunk_text", eidx)
```

### 2.2 graphrag_wcc_exec

**功能**：计算弱连通分量（已修补为有向图也沿入边传播）。

**输出**：

```text
wcc_labels.bin      # uint32[n_vertices]，每个顶点的 component id
wcc_summary.txt     # num_vertices / num_components
```

### 2.3 graphrag_pagerank_exec

**功能**：计算 PageRank。

**输出**：

```text
pagerank_scores.bin   # float32[n_vertices]
pagerank_summary.txt  # num_vertices / sum_scores / max_score 等
```

### 2.4 graphrag_bfs_exec（当前不建议使用）

MatrixGraph 原 BFS 内核只能展开第 0 层，因此 `MatrixGraphBackend.bfs()` 和 `run_matrixgraph_bfs.py` 都回退到 Python CSR。该二进制保留作为占位，待内核修复后切回。

## 3. Python 端接口

### 3.1 MatrixGraphRunner

`src/graphrag/kg/matrixgraph_runner.py` 封装所有二进制调用：

```python
runner = MatrixGraphRunner(
    matrixgraph_root="third_party/MatrixGraph",
    binary_dir=None,  # 默认 <matrixgraph_root>/bin
)

# GraphRAG 检索
result = runner.run_expand(csr, seeds=[0, 1], k=2, max_degree=10)
edge_indices = result["edge_indices"]

# 从实体名直接调用
result = runner.expand_from_entities(
    csr, ["net income", "director"], name_to_id, k=2, max_degree=10
)
```

### 3.2 MatrixGraphBackend

`src/graphrag/kg/backends/matrixgraph_backend.py` 继承 `CSRBackend`：

```python
backend = create_backend_from_config({
    "backend": "matrixgraph",
    "matrixgraph_root": "third_party/MatrixGraph",
})
backend.load("outputs/kg_graph_csr.pkl")

# 返回可直接给 LLM 的三元组列表
triplets = backend.expand(["net income"], k=2, max_degree=10)
```

返回的每个字典包含 `edge_index` 以及 `edge_attributes` 中的所有字段（`entity`、`relationship`、`target`、`chunk_text`、来源元数据等）。

## 4. 与 RAGRetriever 的对接（TODO）

当前 `RAGRetriever` 使用 `KGStore.multi_hop_neighbors()` 做图扩展。后续可以：

1. 在 `RAGRetriever` 中增加 `use_matrixgraph_expand: bool` 配置；
2. 向量召回得到种子实体名后，调用 `backend.expand(seed_names, k, max_degree)`；
3. 把返回的三元组与向量召回结果去重、融合，形成最终 `context`。

这一步暂时作为可选项保留；默认仍使用 Python CSR 的 `multi_hop_neighbors`，以保证稳定性。
