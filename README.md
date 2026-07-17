# GraphRAG 学习项目

一个从零开始、逐步搭建的 GraphRAG（基于知识图谱的检索增强生成）学习型项目。

使用数据：
- **QA Benchmark**: `data/FinReflectKG-MultiHopQA/` — 555 条金融多跳问答，带证据路径。
- **Knowledge Graph**: `data/FinReflectKG/data/` — 103 个 parquet 文件，约 1751 万三元组。

## 文档

详细文档见 [`docs/`](docs/index.md)：

- [架构设计](docs/architecture.md)
- [数据层](docs/data.md)
- [KG 格式](docs/kg_format.md)
- [图后端](docs/backends.md)
- [开发日志](docs/development_log.md)

## 项目目标

1. 理解 GraphRAG 的完整流程：建图 → 索引 → 检索 → 生成 → 评估。
2. 在可控规模（采样子图）上跑通端到端 QA。
3. 代码保持模块化，每一步都可独立学习和调试。

## 目录结构

```
.
├── config/                 # 配置文件
│   └── default.yaml        # 默认配置
├── data/                   # 原始数据（不提交）
│   ├── FinReflectKG/
│   └── FinReflectKG-MultiHopQA/
├── outputs/                # 索引、结果等中间产物（不提交）
├── scripts/                # 可独立运行的脚本
│   ├── inspect_data.py     # 查看数据样例
│   ├── build_index.py      # 构建索引
│   ├── run_qa.py           # 运行问答
│   └── evaluate.py         # 评估结果
├── src/graphrag/           # 核心代码
│   ├── data/               # 数据加载
│   ├── kg/                 # 知识图谱存储与构建
│   │   ├── backends/       # 图计算后端（NetworkX / MatrixGraph）
│   │   ├── formats/        # 图存储格式（ImmutableCSR + Attributes）
│   │   ├── converters/     # 数据格式转换器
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

## 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 快速开始（待填充）

1. 查看数据：
   ```bash
   python scripts/inspect_data.py --kg_sample 100 --qa_sample 3
   ```

2. 构建索引：
   ```bash
   python scripts/build_index.py
   ```

3. 运行问答：
   ```bash
   python scripts/run_qa.py --limit 10
   ```

4. 评估结果：
   ```bash
   python scripts/evaluate.py outputs/predictions.json
   ```

## 学习路线

1. **数据层**：学会加载 parquet 三元组和 QA JSON。
2. **图存储层**：
   - 用 `KGStore` 统一接口管理三元组；
   - 底层可切换两种后端：
     - `NetworkXBackend`：本地验证，动态增删；
     - `MatrixGraphBackend`：内部基于 `ImmutableCSR + Attributes` 做本地遍历，需要高性能时导出给 `third_party/MatrixGraph` 做 GPU 加速。
   - 用 `converters/dataframe_converter.py` 把 parquet 三元组转成 CSR + Attributes。
3. **索引层**：给 chunk_text 生成向量，建 FAISS 向量索引。
4. **检索层**：先做语义检索召回子图，再做图扩展（multi-hop）。
5. **生成层**：把检索到的上下文拼成 prompt，调用 LLM 生成答案。
6. **评估层**：用 exact match / F1 / LLM-as-judge 评估答案质量。

## 关于 MatrixGraph 后端

`third_party/MatrixGraph` 是一个 C++/CUDA 图计算库，提供 GPU 加速的 BFS、PageRank、WCC、子图同构等算法。为了在学习过程中既能快速本地验证，又能对接高性能图计算，项目把图操作抽象为 `GraphBackend` 接口：

- `NetworkXBackend`：纯 Python 实现，默认启用，跑通整个流程不需要编译 MatrixGraph。
- `MatrixGraphBackend`：内部用 NumPy 实现 `ImmutableCSR` 拓扑 + 列式 `Attributes` 属性，格式与 MatrixGraph 二进制兼容；基础遍历用本地 CSR 完成，大规模计算时导出给 MatrixGraph GPU 算法。

切换后端只需修改 `config/default.yaml` 中的 `kg.backend`。

## 下一步

骨架已搭好，接下来按上面的顺序逐个模块填充，并解释每一部分的原理和实现。
