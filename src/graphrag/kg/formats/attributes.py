"""列式属性表，兼容 MatrixGraph Attributes 结构。

MatrixGraph 的 Attributes（attributes.h）是列式存储：
每个属性有 name、ValueType、n_rows、data、offsets（list 类型用）、valid mask。

本模块用 Python/NumPy 复现这一结构，用于给 CSR 图中的节点和边附加属性，
例如节点属性 entity_name / entity_type，边属性 relationship / chunk_text。
"""
from enum import IntEnum
from typing import Any, Dict, List, Optional, Union

import numpy as np


class ValueType(IntEnum):
    """与 MatrixGraph attributes.h 中 ValueType 对应。"""

    kInvalid = 0
    kFloat64 = 1
    kFloatList = 2
    kInt = 3
    kIntList = 4
    kString = 5
    kStringList = 6
    kTime = 7
    kTimeList = 8
    kBool = 9
    kFloat32 = 10


class Attribute:
    """单列属性。

    对于标量类型（int/float/bool/string），data 是长度为 n_rows 的数组。
    对于列表类型（IntList/StringList 等），data 是扁平化的所有元素，
    offsets 是长度为 n_rows + 1 的数组，记录每行列表在 data 中的起止位置。
    """

    def __init__(
        self,
        name: str,
        value_type: ValueType,
        data: np.ndarray,
        offsets: Optional[np.ndarray] = None,
        valid: Optional[np.ndarray] = None,
    ) -> None:
        self.name = name
        self.value_type = value_type
        self.data = data
        self.offsets = offsets
        self.valid = valid

        if offsets is None:
            self.n_rows = len(data) if data is not None else 0
        else:
            self.n_rows = len(offsets) - 1
        self.n_elements = len(data) if data is not None else 0

    @classmethod
    def from_string_list(cls, name: str, values: List[str]) -> "Attribute":
        """从字符串列表创建标量字符串属性。"""
        data = np.asarray(values, dtype=object)
        return cls(name, ValueType.kString, data)

    @classmethod
    def from_int_list(cls, name: str, values: List[int]) -> "Attribute":
        """从整数列表创建标量整数属性。"""
        data = np.asarray(values, dtype=np.int64)
        return cls(name, ValueType.kInt, data)

    @classmethod
    def from_float_list(cls, name: str, values: List[float]) -> "Attribute":
        """从浮点数列表创建标量浮点属性。"""
        data = np.asarray(values, dtype=np.float64)
        return cls(name, ValueType.kFloat64, data)

    @classmethod
    def from_bool_list(cls, name: str, values: List[bool]) -> "Attribute":
        """从布尔列表创建标量布尔属性。"""
        data = np.asarray(values, dtype=np.uint8)
        return cls(name, ValueType.kBool, data)

    @classmethod
    def from_string_nested_list(
        cls, name: str, values: List[List[str]]
    ) -> "Attribute":
        """从嵌套字符串列表创建 StringList 属性。"""
        flat = []
        offsets = [0]
        for row in values:
            flat.extend(row)
            offsets.append(len(flat))
        data = np.asarray(flat, dtype=object)
        offsets = np.asarray(offsets, dtype=np.uint32)
        return cls(name, ValueType.kStringList, data, offsets=offsets)

    @classmethod
    def from_int_nested_list(cls, name: str, values: List[List[int]]) -> "Attribute":
        """从嵌套整数列表创建 IntList 属性。"""
        flat = []
        offsets = [0]
        for row in values:
            flat.extend(row)
            offsets.append(len(flat))
        data = np.asarray(flat, dtype=np.int64)
        offsets = np.asarray(offsets, dtype=np.uint32)
        return cls(name, ValueType.kIntList, data, offsets=offsets)


class Attributes:
    """属性表：name → Attribute 的映射。

    对应 MatrixGraph 中的 Attributes 结构，包含一个 entity_id 和若干 Attribute 列。
    """

    def __init__(self, entity_id: int = 0) -> None:
        self.entity_id = entity_id
        self._attrs: Dict[str, Attribute] = {}

    def add_attribute(self, attr: Attribute) -> None:
        """添加一列属性。"""
        self._attrs[attr.name] = attr

    def get_attribute(self, name: str) -> Optional[Attribute]:
        """获取属性列。"""
        return self._attrs.get(name)

    def list_attributes(self) -> List[str]:
        """列出所有属性名。"""
        return list(self._attrs.keys())

    def _check_valid(self, attr: Attribute, row: int) -> None:
        """检查某行属性值是否有效。"""
        if attr.valid is not None and not attr.valid[row]:
            raise ValueError(f"Attribute '{attr.name}' row {row} is invalid (null)")

    def get_string(self, name: str, row: int) -> str:
        """获取字符串属性值。"""
        attr = self._get_typed_attr(name, ValueType.kString)
        self._check_valid(attr, row)
        return str(attr.data[row])

    def get_int(self, name: str, row: int) -> int:
        """获取整数属性值。"""
        attr = self._get_typed_attr(name, ValueType.kInt)
        self._check_valid(attr, row)
        return int(attr.data[row])

    def get_float(self, name: str, row: int) -> float:
        """获取浮点属性值。"""
        attr = self._get_typed_attr(name, ValueType.kFloat64)
        self._check_valid(attr, row)
        return float(attr.data[row])

    def get_bool(self, name: str, row: int) -> bool:
        """获取布尔属性值。"""
        attr = self._get_typed_attr(name, ValueType.kBool)
        self._check_valid(attr, row)
        return bool(attr.data[row])

    def get_list(self, name: str, row: int) -> List[Any]:
        """获取列表属性值（IntList / StringList / FloatList / TimeList）。"""
        attr = self.get_attribute(name)
        if attr is None:
            raise KeyError(f"Attribute '{name}' not found")
        if attr.offsets is None:
            raise TypeError(f"Attribute '{name}' is not a list type")
        self._check_valid(attr, row)
        start = int(attr.offsets[row])
        end = int(attr.offsets[row + 1])
        return attr.data[start:end].tolist()

    def _get_typed_attr(self, name: str, expected_type: ValueType) -> Attribute:
        """获取指定类型的属性列，类型不匹配时报错。"""
        attr = self.get_attribute(name)
        if attr is None:
            raise KeyError(f"Attribute '{name}' not found")
        if attr.value_type != expected_type:
            raise TypeError(
                f"Attribute '{name}' type {attr.value_type.name} != expected {expected_type.name}"
            )
        return attr

    def to_matrixgraph_format(self) -> Dict[str, Any]:
        """转换为 MatrixGraph 可消费的列式描述。

        返回一个 dict，包含 entity_id 和属性列表。每个属性描述为：
            {
                "name": str,
                "type": int (ValueType),
                "n_rows": int,
                "n_elements": int,
                "data": np.ndarray,
                "offsets": Optional[np.ndarray],
                "valid": Optional[np.ndarray],
            }
        后续如果要传给 MatrixGraph 的 DeviceAttributes，可以基于这个描述做 H2D 拷贝。
        """
        attr_list = []
        for attr in self._attrs.values():
            attr_list.append(
                {
                    "name": attr.name,
                    "type": int(attr.value_type),
                    "n_rows": attr.n_rows,
                    "n_elements": attr.n_elements,
                    "data": attr.data,
                    "offsets": attr.offsets,
                    "valid": attr.valid,
                }
            )
        return {"entity_id": self.entity_id, "attributes": attr_list}

    @classmethod
    def from_dict(
        cls, data: Dict[str, Union[List[Any], np.ndarray]], entity_id: int = 0
    ) -> "Attributes":
        """从字典快速构建 Attributes，自动推断类型。

        目前支持：
            - List[str] / np.ndarray(object) -> kString
            - List[int] / np.ndarray(int) -> kInt
            - List[float] / np.ndarray(float) -> kFloat64
            - List[bool] -> kBool
            - List[List[str]] -> kStringList
            - List[List[int]] -> kIntList
        """
        attrs = cls(entity_id=entity_id)
        for name, values in data.items():
            if isinstance(values, np.ndarray):
                if values.dtype == object or values.dtype.kind in ("U", "S"):
                    attr = Attribute.from_string_list(name, values.tolist())
                elif np.issubdtype(values.dtype, np.integer):
                    attr = Attribute.from_int_list(name, values.tolist())
                elif np.issubdtype(values.dtype, np.floating):
                    attr = Attribute.from_float_list(name, values.tolist())
                else:
                    raise TypeError(f"Unsupported numpy dtype for attribute '{name}': {values.dtype}")
            elif isinstance(values, list):
                if not values:
                    attr = Attribute.from_string_list(name, values)
                elif isinstance(values[0], list):
                    if isinstance(values[0][0], str):
                        attr = Attribute.from_string_nested_list(name, values)
                    elif isinstance(values[0][0], int):
                        attr = Attribute.from_int_nested_list(name, values)
                    else:
                        raise TypeError(f"Unsupported nested list type for attribute '{name}'")
                elif isinstance(values[0], str):
                    attr = Attribute.from_string_list(name, values)
                elif isinstance(values[0], bool):
                    attr = Attribute.from_bool_list(name, values)
                elif isinstance(values[0], int):
                    attr = Attribute.from_int_list(name, values)
                elif isinstance(values[0], float):
                    attr = Attribute.from_float_list(name, values)
                else:
                    raise TypeError(f"Unsupported type for attribute '{name}': {type(values[0])}")
            else:
                raise TypeError(f"Unsupported value type for attribute '{name}': {type(values)}")
            attrs.add_attribute(attr)
        return attrs
