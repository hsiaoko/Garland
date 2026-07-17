"""把 parquet 三元组 DataFrame 转换为 ImmutableCSR + Attributes。

注意：MatrixGraph 的 ImmutableCSR 是简单有向图（同一对节点间只保留一条边），
而 FinReflectKG 是多重图（同一对实体间可能有多种关系）。
因此本转换器默认对 (entity, target) 去重，构建 KG 的拓扑投影，
用于 BFS、PageRank、WCC 等纯拓扑计算；边属性保留去重后第一条关系的信息。
"""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from graphrag.kg.formats.attributes import Attribute, Attributes
from graphrag.kg.formats.immutable_csr import ImmutableCSR


def encode_entities(df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[int, str]]:
    """把 entity / target 字符串映射为连续整数全局 ID。

    全局 ID 从 0 开始连续编号，保证 MatrixGraph 能直接消费。

    Returns:
        (name_to_id, id_to_name)
    """
    entities = pd.concat([df["entity"], df["target"]]).unique()
    # 排序可让结果稳定，也便于调试
    entities = np.sort(entities)
    name_to_id = {name: int(i) for i, name in enumerate(entities)}
    id_to_name = {int(i): name for i, name in enumerate(entities)}
    return name_to_id, id_to_name


def df_to_immutable_csr(
    df: pd.DataFrame,
    entity_col: str = "entity",
    relation_col: str = "relationship",
    target_col: str = "target",
) -> Tuple[ImmutableCSR, Dict[int, str], Dict[str, int]]:
    """把三元组 DataFrame 转成 ImmutableCSR。

    步骤：
        1. 对 (entity, target) 去重，得到简单有向图；
        2. 把字符串实体编码为连续全局 ID；
        3. 构建 edge list 并生成 CSR；
        4. 返回 CSR 和双向 ID 映射。

    Returns:
        (csr, id_to_name, name_to_id)
    """
    name_to_id, id_to_name = encode_entities(df)

    # 去重：同一对节点只保留一条边（取第一次出现）
    simple_df = df[[entity_col, target_col]].drop_duplicates().reset_index(drop=True)

    edges = [
        (name_to_id[src], name_to_id[dst])
        for src, dst in zip(simple_df[entity_col], simple_df[target_col])
    ]

    csr = ImmutableCSR()
    csr.build_from_edgelist(edges)
    return csr, id_to_name, name_to_id


def build_node_attributes(
    df: pd.DataFrame,
    id_to_name: Dict[int, str],
    name_to_id: Dict[str, int],
    entity_col: str = "entity",
    target_col: str = "target",
    entity_type_col: str = "entity_type",
    target_type_col: str = "target_type",
    year_col: str = "year",
) -> Attributes:
    """构建节点属性表。

    节点属性包括：
        - entity_name：实体原始名称（string）
        - entity_type：实体类型（string），同一实体在头/尾出现时可能不同，取最频繁值
        - first_seen_year：该实体首次出现的年份（int）

    Args:
        df: 原始三元组 DataFrame。
        id_to_name: 全局 ID → 实体名字。
        name_to_id: 实体名字 → 全局 ID。
        entity_col / target_col：头/尾实体列名。
        entity_type_col / target_type_col：头/尾实体类型列名。
        year_col：年份列名。

    Returns:
        节点 Attributes。
    """
    num_vertices = len(id_to_name)

    names = [""] * num_vertices
    types = [""] * num_vertices
    first_years = [0] * num_vertices

    # 先处理 entity 列
    for _, row in df.iterrows():
        e_name = row[entity_col]
        e_type = row[entity_type_col]
        e_year = int(row[year_col])
        eid = name_to_id[e_name]

        if names[eid] == "":
            names[eid] = e_name
            types[eid] = e_type
            first_years[eid] = e_year
        else:
            first_years[eid] = min(first_years[eid], e_year)

    # 再处理 target 列（补充可能只在 target 出现的实体）
    for _, row in df.iterrows():
        t_name = row[target_col]
        t_type = row[target_type_col]
        t_year = int(row[year_col])
        tid = name_to_id[t_name]

        if names[tid] == "":
            names[tid] = t_name
            types[tid] = t_type
            first_years[tid] = t_year
        else:
            first_years[tid] = min(first_years[tid], t_year)

    # 对于类型冲突的实体，取最频繁类型
    type_votes: Dict[int, Dict[str, int]] = {i: {} for i in range(num_vertices)}
    for _, row in df.iterrows():
        for col_name, col_type in [(entity_col, entity_type_col), (target_col, target_type_col)]:
            eid = name_to_id[row[col_name]]
            t = row[col_type]
            type_votes[eid][t] = type_votes[eid].get(t, 0) + 1
    for eid, votes in type_votes.items():
        if votes:
            types[eid] = max(votes.items(), key=lambda x: x[1])[0]

    attrs = Attributes(entity_id=0)
    attrs.add_attribute(Attribute.from_string_list("entity_name", names))
    attrs.add_attribute(Attribute.from_string_list("entity_type", types))
    attrs.add_attribute(Attribute.from_int_list("first_seen_year", first_years))
    return attrs


def build_edge_attributes(
    df: pd.DataFrame,
    name_to_id: Dict[str, int],
    csr: ImmutableCSR,
    entity_col: str = "entity",
    relation_col: str = "relationship",
    target_col: str = "target",
    chunk_text_col: str = "chunk_text",
    source_file_col: str = "source_file",
    page_id_col: str = "page_id",
    chunk_id_col: str = "chunk_id",
    year_col: str = "year",
    ticker_col: str = "ticker",
) -> Attributes:
    """构建边属性表，顺序与 CSR 的 outgoing_edges 对齐。

    由于 CSR 构建时对边按源节点分组，我们使用 csr.outgoing_edge_input_order
    把 DataFrame 中的边属性重排到 CSR 边顺序。

    属性包括：
        - src_local_id / dst_local_id：局部 ID（int）
        - src_global_id / dst_global_id：全局 ID（int）
        - relationship：关系名（string）
        - chunk_text：上下文文本（string）
        - source_file / page_id / chunk_id：来源（string）
        - year：年份（int）
        - ticker：公司 ticker（string）
    """
    # 去重后的边，与 df_to_immutable_csr 保持一致
    simple_df = df[[entity_col, target_col, relation_col, chunk_text_col,
                    source_file_col, page_id_col, chunk_id_col, year_col, ticker_col]].drop_duplicates(
        subset=[entity_col, target_col]
    ).reset_index(drop=True)

    if len(simple_df) != csr.num_outgoing_edges:
        raise ValueError(
            f"Edge count mismatch: simple_df has {len(simple_df)} edges, "
            f"CSR has {csr.num_outgoing_edges} outgoing edges"
        )

    # 计算每条去重边在 CSR outgoing_edges 中的位置
    order = csr.outgoing_edge_input_order
    if order is None:
        raise RuntimeError("CSR does not have outgoing_edge_input_order; build_from_edgelist not called")

    # 为每条去重边预分配属性槽
    num_edges = csr.num_outgoing_edges
    src_local = [0] * num_edges
    dst_local = [0] * num_edges
    src_global = [0] * num_edges
    dst_global = [0] * num_edges
    relationships = [""] * num_edges
    chunk_texts = [""] * num_edges
    source_files = [""] * num_edges
    page_ids = [""] * num_edges
    chunk_ids = [""] * num_edges
    years = [0] * num_edges
    tickers = [""] * num_edges

    for input_idx, row in simple_df.iterrows():
        s_name = row[entity_col]
        t_name = row[target_col]
        s_gid = name_to_id[s_name]
        t_gid = name_to_id[t_name]
        s_lid = csr.global_id_to_local_id(s_gid)
        t_lid = csr.global_id_to_local_id(t_gid)

        csr_idx = int(order[input_idx])
        src_local[csr_idx] = s_lid
        dst_local[csr_idx] = t_lid
        src_global[csr_idx] = s_gid
        dst_global[csr_idx] = t_gid
        relationships[csr_idx] = row[relation_col]
        chunk_texts[csr_idx] = row[chunk_text_col]
        source_files[csr_idx] = row[source_file_col]
        page_ids[csr_idx] = row[page_id_col]
        chunk_ids[csr_idx] = row[chunk_id_col]
        years[csr_idx] = int(row[year_col])
        tickers[csr_idx] = row[ticker_col]

    attrs = Attributes(entity_id=1)  # entity_id=1 表示这是边属性表
    attrs.add_attribute(Attribute.from_int_list("src_local_id", src_local))
    attrs.add_attribute(Attribute.from_int_list("dst_local_id", dst_local))
    attrs.add_attribute(Attribute.from_int_list("src_global_id", src_global))
    attrs.add_attribute(Attribute.from_int_list("dst_global_id", dst_global))
    attrs.add_attribute(Attribute.from_string_list("relationship", relationships))
    attrs.add_attribute(Attribute.from_string_list("chunk_text", chunk_texts))
    attrs.add_attribute(Attribute.from_string_list("source_file", source_files))
    attrs.add_attribute(Attribute.from_string_list("page_id", page_ids))
    attrs.add_attribute(Attribute.from_string_list("chunk_id", chunk_ids))
    attrs.add_attribute(Attribute.from_int_list("year", years))
    attrs.add_attribute(Attribute.from_string_list("ticker", tickers))
    return attrs
