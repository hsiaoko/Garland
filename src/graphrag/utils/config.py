"""配置加载工具。

统一从 YAML 文件加载配置，支持：
- 把相对路径解析为项目根目录下的绝对路径；
- 用 `${VAR_NAME}` 或 `${VAR_NAME:-default_value}` 从环境变量注入值。
"""
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::-(.*?))?\}")


def _expand_env_vars(value: Any) -> Any:
    """递归展开配置树中的环境变量。

    支持两种写法：
        - ${VAR_NAME}：直接用环境变量值替换；
        - ${VAR_NAME:-default}：环境变量不存在时用默认值。
    """
    if isinstance(value, str):
        def replace(match: re.Match) -> str:
            var_name = match.group(1)
            default = match.group(2)
            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            if default is not None:
                return default
            raise ValueError(
                f"Environment variable '{var_name}' is not set and no default provided"
            )

        return _ENV_PATTERN.sub(replace, value)

    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]

    return value


def _get_nested(config: Dict[str, Any], key_path: str) -> Any:
    """用点号路径访问嵌套字典，如 'data.kg_dir'。"""
    keys = key_path.split(".")
    value = config
    for key in keys:
        value = value[key]
    return value


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """加载 YAML 配置文件。

    默认加载项目根目录下的 ``config/default.yaml``；
    若显式传入 ``config_path``，则加载指定文件。
    加载后递归展开 ``${VAR}`` 和 ``${VAR:-default}`` 环境变量。

    Args:
        config_path: 配置文件路径。默认为项目根目录下的 config/default.yaml。

    Returns:
        配置字典。
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[3] / "config" / "default.yaml"
    else:
        config_path = Path(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config = _expand_env_vars(config)
    return config


def resolve_path(path_value: str) -> Path:
    """把配置里的相对路径解析为相对于项目根目录的绝对路径。"""
    root = Path(__file__).resolve().parents[3]
    return root / path_value


def get_path(config: Dict[str, Any], key_path: str) -> Path:
    """从配置中读取路径并解析为绝对路径。

    Args:
        config: 配置字典。
        key_path: 点号分隔的嵌套路径，如 'data.kg_dir'。

    Returns:
        项目根目录下的绝对路径。
    """
    return resolve_path(_get_nested(config, key_path))
