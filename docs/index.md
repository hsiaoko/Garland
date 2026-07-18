# GraphRAG 学习项目文档

本项目是一个从零搭建的 GraphRAG（基于知识图谱的检索增强生成）学习型项目，使用 FinReflectKG 金融知识图谱和多跳 QA benchmark。

## 快速导航

- [项目架构](architecture.md) — 整体模块划分和数据流
- [数据层](data.md) — KG 和 QA 数据的加载与统计
- [知识图谱格式](kg_format.md) — ImmutableCSR + Attributes 设计
- [图后端](backends.md) — CSR / MatrixGraph 后端说明
- [MatrixGraph 输入输出约定](matrixgraph_io.md) — CSR + Attributes 数据契约与 expand 算子
- [开发日志](development_log.md) — 功能实现记录

## 快速开始

```bash
# 查看数据样例
PYTHONPATH=src python scripts/inspect_data.py --kg_sample 1000 --qa_sample 3
```

## 项目目标

1. 理解 GraphRAG 完整流程：建图 → 索引 → 检索 → 生成 → 评估。
2. 在可控规模（采样子图）上跑通端到端 QA。
3. 代码保持模块化，每一步都可独立学习和调试。
