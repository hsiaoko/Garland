# 知识图谱格式：ImmutableCSR + Attributes

## 为什么用 CSR

- **内存紧凑**：用 `indptr` 和 `indices` 存稀疏图，比邻接表更省空间。
- **遍历高效**：按源节点连续存储出边，CPU 缓存友好。
- **与 MatrixGraph 兼容**：可以直接导出为 MatrixGraph 二进制格式。

## ImmutableCSR

Python 实现在 `src/graphrag/kg/formats/immutable_csr.py`。

### 核心字段

| 字段 | 含义 | 长度 |
|------|------|------|
| `globalid_by_localid` | 局部 ID → 全局 ID | `num_vertices` |
| `localid_by_globalid` | 全局 ID → 局部 ID | `max_vid + 1` |
| `indegree` / `outdegree` | 入度 / 出度 | `num_vertices` |
| `in_offset` / `out_offset` | CSR 偏移数组 | `num_vertices + 1` |
| `incoming_edges` / `outgoing_edges` | 邻居局部 ID | `num_edges` |
| `edges_globalid_by_localid` | 边局部 ID → 全局 ID | `max_vid + 1` |
| `vertex_labels` | 节点标签 | `num_vertices` |

### 构建方式

```python
from graphrag.kg.formats.immutable_csr import ImmutableCSR

csr = ImmutableCSR()
csr.build_from_edgelist([(0, 1), (0, 2), (1, 2)])

print(csr.stats())
print(csr.get_outgoing_edges(0))  # 局部 ID 0 的出边
```

### MatrixGraph 二进制格式

`ImmutableCSR.write()` 输出：

```
output_dir/
├── meta.yaml
├── graphs/
│   └── 0.bin
└── label/
    └── 0.bin
```

`graphs/0.bin` 按顺序包含 9 个 `uint32_t` 数组，与 MatrixGraph `ImmutableCSR::Write()` 完全一致。

## Attributes

Python 实现在 `src/graphrag/kg/formats/attributes.py`。

### 设计

- 列式存储：每个属性一列。
- 标量类型：`kString`、`kInt`、`kFloat64`、`kBool`。
- 列表类型：`kStringList`、`kIntList`，用 `data` + `offsets` 表示变长列表。
- 与 MatrixGraph `attributes.h` 中的 `Attribute` / `Attributes` 结构语义对应。

### 使用示例

```python
from graphrag.kg.formats.attributes import Attributes

attrs = Attributes.from_dict({
    "name": ["a", "b", "c"],
    "year": [2022, 2023, 2024],
    "aliases": [["A", "B"], ["C"], ["D", "E"]],
})

print(attrs.get_string("name", 1))   # b
print(attrs.get_list("aliases", 2))  # ['D', 'E']
```

## 从 DataFrame 转换

```python
import pandas as pd
from graphrag.kg.converters.dataframe_converter import (
    df_to_immutable_csr,
    build_node_attributes,
    build_edge_attributes,
)

df = pd.read_parquet("data/FinReflectKG/data/train-00000-of-00103.parquet")
csr, id_to_name, name_to_id = df_to_immutable_csr(df)
node_attrs = build_node_attributes(df, id_to_name, name_to_id)
edge_attrs = build_edge_attributes(df, name_to_id, csr)
```

注意：MatrixGraph 的 CSR 是简单图，转换时会对 `(entity, target)` 去重。
拓扑只留一条边，但**边属性保全所有关系**（20.6% 的节点对是多关系的）：
首条关系为主列，其余关系按对齐的 `alt_relations` / `alt_chunk_texts` /
`alt_years` / `alt_source_files` / `alt_page_ids` 列表列存储；
`get_neighbors` 按关系逐条展开，`get_edge_metadata(e, t, relation=r)`
返回该关系自己的记录。
