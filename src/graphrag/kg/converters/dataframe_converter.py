"""把 parquet 三元组 DataFrame 转换为 ImmutableCSR + Attributes。

注意：MatrixGraph 的 ImmutableCSR 是简单有向图（同一对节点间只保留一条边），
而 FinReflectKG 是多重图（同一对实体间可能有多种关系——实测 20.6% 的
节点对是多关系的，全图 230 万条去重关系边）。
因此本转换器对 (entity, target) 去重构建拓扑投影（BFS、PageRank、WCC
等纯拓扑计算用），但**边属性保全所有关系**：首条关系为主列（relationship/
chunk_text/year/...，与原行为一致），其余关系按对齐的 alt_* 列表列存储
（alt_relations / alt_chunk_texts / alt_years / alt_source_files /
alt_page_ids），backend 的 get_neighbors 按关系逐条展开。
"""
from typing import Dict, List, Optional, Tuple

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

    # name ↔ id 是双射，names 直接由 id_to_name 生成（原实现的首现赋值
    # 与此等价：names[eid] 恒等于 id_to_name[eid]）
    names = [id_to_name[i] for i in range(num_vertices)]

    # 头/尾出现拼成一张表，一次 map 成 id（全量 17.5M 行时 iterrows
    # 三轮循环要小时级，向量化后秒级）
    head = df[[entity_col, entity_type_col, year_col]].rename(
        columns={entity_col: "name", entity_type_col: "type", year_col: "year"})
    tail = df[[target_col, target_type_col, year_col]].rename(
        columns={target_col: "name", target_type_col: "type", year_col: "year"})
    appear = pd.concat([head, tail], ignore_index=True)
    ids = appear["name"].map(name_to_id).to_numpy()

    # first_seen_year：头尾出现取最小（与原两轮 min 等价）
    yrs = pd.to_numeric(appear["year"], errors="coerce").fillna(0) \
            .astype(np.int64).to_numpy()
    first_years_arr = np.full(num_vertices, np.iinfo(np.int64).max,
                              dtype=np.int64)
    np.minimum.at(first_years_arr, ids, yrs)
    first_years = np.where(
        first_years_arr == np.iinfo(np.int64).max, 0, first_years_arr).tolist()

    # entity_type：头尾出现中最频繁值（与原投票循环等价）
    counts = (appear.assign(_id=ids)
              .groupby(["_id", "type"], sort=False).size()
              .reset_index(name="n"))
    best = (counts.sort_values(["_id", "n"], ascending=[True, False])
            .drop_duplicates("_id"))
    types_arr = np.full(num_vertices, "", dtype=object)
    types_arr[best["_id"].to_numpy()] = best["type"].to_numpy(dtype=object)
    types = types_arr.tolist()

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
    # 主边（每对首条）与原行为一致：先在 (对,关系) 上去重，再取每对首条
    # ——与直接在 (entity,target) 上去重的首条是同一条（顺序保持）
    base_cols = [entity_col, target_col, relation_col, chunk_text_col,
                 source_file_col, page_id_col, chunk_id_col, year_col, ticker_col]
    rel_df = df[base_cols].drop_duplicates(
        subset=[entity_col, target_col, relation_col])
    primary_mask = ~rel_df.duplicated(subset=[entity_col, target_col])
    simple_df = rel_df[primary_mask].reset_index(drop=True)

    # 多关系保全：每对除首条外，每个关系的首条记录（2.3M 条）按对聚合
    alt_df = rel_df[~primary_mask]
    alt_map: Dict[tuple, list] = {}
    for rec in alt_df.itertuples(index=False):
        key = (getattr(rec, entity_col), getattr(rec, target_col))
        alt_map.setdefault(key, []).append(rec)
    alt_rel_nested: List[list] = []
    alt_chunk_nested: List[list] = []
    alt_year_nested: List[list] = []
    alt_file_nested: List[list] = []
    alt_page_nested: List[list] = []
    for e, t in zip(simple_df[entity_col], simple_df[target_col]):
        rows = alt_map.get((e, t))
        if rows:
            alt_rel_nested.append([str(getattr(r, relation_col)) for r in rows])
            alt_chunk_nested.append(
                [str(getattr(r, chunk_text_col) or "") for r in rows])
            alt_file_nested.append(
                [str(getattr(r, source_file_col) or "") for r in rows])
            alt_page_nested.append(
                [str(getattr(r, page_id_col) or "") for r in rows])
            yr_list = []
            for r in rows:
                try:
                    yr_list.append(int(getattr(r, year_col)))
                except (TypeError, ValueError):
                    yr_list.append(0)
            alt_year_nested.append(yr_list)
        else:
            alt_rel_nested.append([])
            alt_chunk_nested.append([])
            alt_file_nested.append([])
            alt_page_nested.append([])
            alt_year_nested.append([])

    if len(simple_df) != csr.num_outgoing_edges:
        raise ValueError(
            f"Edge count mismatch: simple_df has {len(simple_df)} edges, "
            f"CSR has {csr.num_outgoing_edges} outgoing edges"
        )

    # 计算每条去重边在 CSR outgoing_edges 中的位置
    order = csr.outgoing_edge_input_order
    if order is None:
        raise RuntimeError("CSR does not have outgoing_edge_input_order; build_from_edgelist not called")
    order = np.asarray(order)

    # 向量化重排：order[input_idx] = csr 边序位置，numpy 花式索引一次完成
    # （原 iterrows 循环对全量 ~6.7M 去重边要分钟到小时级）
    num_edges = csr.num_outgoing_edges
    s_gid = simple_df[entity_col].map(name_to_id).to_numpy()
    t_gid = simple_df[target_col].map(name_to_id).to_numpy()
    lid_map = csr.localid_by_globalid
    s_lid = lid_map[s_gid].astype(np.int64)
    t_lid = lid_map[t_gid].astype(np.int64)
    yrs = pd.to_numeric(simple_df[year_col], errors="coerce").fillna(0) \
            .astype(np.int64).to_numpy()

    src_global = np.empty(num_edges, dtype=np.int64)
    dst_global = np.empty(num_edges, dtype=np.int64)
    src_local = np.empty(num_edges, dtype=np.int64)
    dst_local = np.empty(num_edges, dtype=np.int64)
    years = np.empty(num_edges, dtype=np.int64)
    relationships = np.empty(num_edges, dtype=object)
    chunk_texts = np.empty(num_edges, dtype=object)
    source_files = np.empty(num_edges, dtype=object)
    page_ids = np.empty(num_edges, dtype=object)
    chunk_ids = np.empty(num_edges, dtype=object)
    tickers = np.empty(num_edges, dtype=object)

    src_global[order] = s_gid
    dst_global[order] = t_gid
    src_local[order] = s_lid
    dst_local[order] = t_lid
    years[order] = yrs
    relationships[order] = simple_df[relation_col].to_numpy(dtype=object)
    chunk_texts[order] = simple_df[chunk_text_col].to_numpy(dtype=object)
    source_files[order] = simple_df[source_file_col].to_numpy(dtype=object)
    page_ids[order] = simple_df[page_id_col].to_numpy(dtype=object)
    chunk_ids[order] = simple_df[chunk_id_col].to_numpy(dtype=object)
    tickers[order] = simple_df[ticker_col].to_numpy(dtype=object)

    # alt_* 列表列同样按 CSR 边序重排（object 数组逐槽赋值）
    def _scatter_nested(nested: List[list]) -> np.ndarray:
        tmp = np.empty(len(nested), dtype=object)
        tmp[:] = nested
        out = np.empty(num_edges, dtype=object)
        out[order] = tmp
        return out

    alt_rel_arr = _scatter_nested(alt_rel_nested)
    alt_chunk_arr = _scatter_nested(alt_chunk_nested)
    alt_file_arr = _scatter_nested(alt_file_nested)
    alt_page_arr = _scatter_nested(alt_page_nested)
    alt_year_arr = _scatter_nested(alt_year_nested)

    attrs = Attributes(entity_id=1)  # entity_id=1 表示这是边属性表
    attrs.add_attribute(Attribute.from_int_list("src_local_id", src_local.tolist()))
    attrs.add_attribute(Attribute.from_int_list("dst_local_id", dst_local.tolist()))
    attrs.add_attribute(Attribute.from_int_list("src_global_id", src_global.tolist()))
    attrs.add_attribute(Attribute.from_int_list("dst_global_id", dst_global.tolist()))
    attrs.add_attribute(Attribute.from_string_list("relationship", relationships.tolist()))
    attrs.add_attribute(Attribute.from_string_list("chunk_text", chunk_texts.tolist()))
    attrs.add_attribute(Attribute.from_string_list("source_file", source_files.tolist()))
    attrs.add_attribute(Attribute.from_string_list("page_id", page_ids.tolist()))
    attrs.add_attribute(Attribute.from_string_list("chunk_id", chunk_ids.tolist()))
    attrs.add_attribute(Attribute.from_int_list("year", years.tolist()))
    attrs.add_attribute(Attribute.from_string_list("ticker", tickers.tolist()))
    # 多关系保全列（与主列同序对齐；空列表 = 该对只有单关系）
    attrs.add_attribute(Attribute.from_string_nested_list(
        "alt_relations", alt_rel_arr.tolist()))
    attrs.add_attribute(Attribute.from_string_nested_list(
        "alt_chunk_texts", alt_chunk_arr.tolist()))
    attrs.add_attribute(Attribute.from_string_nested_list(
        "alt_source_files", alt_file_arr.tolist()))
    attrs.add_attribute(Attribute.from_string_nested_list(
        "alt_page_ids", alt_page_arr.tolist()))
    attrs.add_attribute(Attribute.from_int_nested_list(
        "alt_years", alt_year_arr.tolist()))
    return attrs
