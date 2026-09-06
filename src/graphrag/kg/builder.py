"""从 DataFrame 三元组建图。"""
from typing import Optional

import pandas as pd

from graphrag.kg.store import KGStore


def build_kg_from_df(
    df: pd.DataFrame,
    store: KGStore,
    entity_col: str = "entity",
    relation_col: str = "relationship",
    target_col: str = "target",
    entity_type_col: str = "entity_type",
    target_type_col: str = "target_type",
    metadata_cols: Optional[list] = None,
) -> KGStore:
    """把三元组 DataFrame 写入 KGStore。

    Args:
        df: 包含三元组的 DataFrame。
        store: 图存储实例。
        entity_col: 头实体列名。
        relation_col: 关系列名。
        target_col: 尾实体列名。
        entity_type_col: 头实体类型列名。
        target_type_col: 尾实体类型列名。
        metadata_cols: 需要保存为元数据的列，None 表示保存全部非核心列。

    Returns:
        构建好的 store。
    """
    if metadata_cols is None:
        # 默认保存除了核心列以外的所有列作为边元数据
        core_cols = {
            entity_col,
            relation_col,
            target_col,
            entity_type_col,
            target_type_col,
        }
        metadata_cols = [c for c in df.columns if c not in core_cols]

    for row in df.itertuples(index=False):
        rec = row._asdict()
        metadata = {col: rec[col] for col in metadata_cols}
        store.add_triplet(
            entity=str(rec[entity_col]),
            relation=str(rec[relation_col]),
            target=str(rec[target_col]),
            entity_type=str(rec[entity_type_col]),
            target_type=str(rec[target_type_col]),
            metadata=metadata,
        )

    return store
