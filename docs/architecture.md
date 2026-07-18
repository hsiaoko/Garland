# 项目架构

## 目录结构

```
.
├── config/                 # 配置文件
│   └── default.yaml        # 默认配置
├── data/                   # 原始数据（不提交）
│   ├── FinReflectKG/           # 知识图谱 parquet
│   └── FinReflectKG-MultiHopQA/ # QA benchmark
├── docs/                   # 项目文档
├── outputs/                # 索引、结果等中间产物（不提交）
├── scripts/                # 可独立运行的脚本
│   ├── inspect_data.py     # 查看数据样例
│   ├── build_index.py      # 构建索引
│   ├── run_qa.py           # 运行问答
│   └── evaluate.py         # 评估结果
├── src/graphrag/           # 核心代码
│   ├── data/               # 数据加载
│   ├── kg/                 # 知识图谱存储与构建
│   │   ├── backends/       # 图计算后端
│   │   ├── formats/        # 图存储格式
│   │   ├── converters/     # 数据格式转换
│   │   ├── store.py        # KGStore 统一入口
│   │   └── builder.py      # 从 DataFrame 建图
│   ├── indexing/           # 向量索引
│   ├── retrieval/          # 检索（向量 + 图）
│   ├── generation/         # 生成（LLM）
│   ├── pipeline/           # 端到端流程
│   ├── evaluation/         # 评估指标
│   └── utils/              # 工具函数
└── tests/                  # 单元测试
```

## 数据流

```
parquet 三元组  ──load_kg_sample()──>  DataFrame
                                    │
                                    ▼
                          converters/dataframe_converter.py
                                    │
                                    ▼
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
              ImmutableCSR                    Attributes
              (图拓扑)                         (节点/边属性)
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
                            KGStore / Backend
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
            CSRBackend（默认）              MatrixGraphBackend
         本地 CSR 遍历 + Attributes          导出给 MatrixGraph GPU
```

## 模块职责

| 模块 | 职责 |
|------|------|
| `data/` | 加载 KG parquet 和 QA JSON，提供采样和过滤 |
| `kg/formats/` | 定义图存储格式：`ImmutableCSR` 和 `Attributes` |
| `kg/converters/` | 把 DataFrame 三元组转换为 CSR + Attributes |
| `kg/backends/` | 图后端抽象和具体实现 |
| `kg/store.py` | 对外统一的 KGStore 接口 |
| `indexing/` | 文本嵌入和 FAISS 向量索引 |
| `retrieval/` | 语义检索、图检索、融合检索 |
| `generation/` | LLM 客户端和 Prompt 构建 |
| `pipeline/` | 端到端索引和查询流程 |
| `evaluation/` | QA 评估指标 |
