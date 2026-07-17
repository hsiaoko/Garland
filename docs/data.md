# 数据层

## 数据来源

### 知识图谱：FinReflectKG

- 路径：`data/FinReflectKG/data/`
- 格式：103 个 parquet 文件
- 规模：约 1751 万三元组
- 每个三元组字段：
  - `entity` / `entity_type`：头实体 / 类型
  - `relationship`：关系
  - `target` / `target_type`：尾实体 / 类型
  - `start_date` / `end_date` / `extraction_type`：时间信息
  - `ticker` / `year` / `source_file` / `page_id` / `chunk_id`：来源信息
  - `chunk_text`：上下文原文
  - `triplet_length` / `chunk_text_length` / `has_context`：辅助统计

### QA Benchmark：FinReflectKG-MultiHopQA

- 路径：`data/FinReflectKG-MultiHopQA/final_master_dataset.json`
- 规模：555 条问题
- 分布：2-hop 290 条，3-hop 265 条
- 每个问题字段：
  - `question_id` / `question` / `answer`
  - `pattern`：推理模式，如 `PERSON -> Has_Stake_In -> ORG -> Discloses -> FIN_METRIC`
  - `entities` / `entity_types`：路径上的实体
  - `hop_count`：跳数
  - `document_relationship`：证据来源关系
  - `path_data`：每跳的证据 chunk

## 加载接口

### KG 加载

```python
from graphrag.data.kg_loader import load_kg_sample, get_relationship_stats

df = load_kg_sample(
    kg_dir="data/FinReflectKG/data",
    rows_per_file=1000,   # 每个 parquet 读取 1000 行；0 表示全部
    tickers=["AAPL"],     # 可选：按 ticker 过滤
    years=[2022, 2023],   # 可选：按年份过滤
)

stats = get_relationship_stats(df, top_k=10)
```

### QA 加载

```python
from graphrag.data.qa_loader import load_qa, list_questions, filter_by_hop

qa_data = load_qa("data/FinReflectKG-MultiHopQA/final_master_dataset.json")
questions = list_questions(qa_data)
two_hop = filter_by_hop(questions, 2)
```

## 命令行工具

```bash
PYTHONPATH=src python scripts/inspect_data.py --kg_sample 1000 --qa_sample 3
```

参数：
- `--config`：配置文件路径
- `--kg_sample`：每个 parquet 读取行数
- `--qa_sample`：打印的 QA 样例数
