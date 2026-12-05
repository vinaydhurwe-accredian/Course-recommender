"""Versioned YAML configuration loader for ProgramMatch AI.

Uses PyYAML if installed, with a strict stdlib-only YAML subset parser fallback so no
extra third-party dependencies are required.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import BASE_DIR

CONFIG_DIR = BASE_DIR / "config"

REQUIRED_CONFIG_FILES = (
    "weights.yaml",
    "designation_map.yaml",
    "track_transition.yaml",
    "function_fit.yaml",
)


def _strip_comment(line: str) -> str:
    """Remove trailing YAML comments outside single or double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar value into Python bool/int/float/None/str."""
    val = raw.strip()
    if val == "":
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    lower = val.lower()
    if lower in {"null", "~", "none"}:
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    # Inline list syntax e.g. [a, b, c]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
            return int(val)
        return float(val)
    except ValueError:
        return val


def _split_key_value(text: str) -> Tuple[str, Optional[str]]:
    """Split a YAML 'key: value' segment respecting quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            next_ch = text[idx + 1] if idx + 1 < len(text) else " "
            if next_ch.isspace() or idx + 1 == len(text):
                raw_key = text[:idx].strip()
                if (raw_key.startswith('"') and raw_key.endswith('"')) or (
                    raw_key.startswith("'") and raw_key.endswith("'")
                ):
                    key = raw_key[1:-1]
                else:
                    key = raw_key
                rest = text[idx + 1 :].strip()
                return key, (rest if rest != "" else None)
    raise ValueError(f"Invalid YAML mapping line: {text!r}")


def _simple_yaml_load(text: str) -> Any:
    """Parse standard indentation-based YAML (mappings, lists, lists of mappings, scalars)."""
    tokens: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    if not tokens:
        return {}

    def _parse_block(start_idx: int, min_indent: int) -> Tuple[Any, int]:
        indent, content = tokens[start_idx]
        if content.startswith("- ") or content == "-":
            return _parse_list(start_idx, indent)
        return _parse_dict(start_idx, indent)

    def _parse_list(start_idx: int, list_indent: int) -> Tuple[List[Any], int]:
        items: List[Any] = []
        idx = start_idx
        while idx < len(tokens):
            indent, content = tokens[idx]
            if indent < list_indent:
                break
            if indent != list_indent or not (content.startswith("- ") or content == "-"):
                break
            after_dash = content[2:].strip() if content.startswith("- ") else ""
            if not after_dash:
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > list_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    items.append(val)
                else:
                    items.append(None)
                continue

            # Check if list item is an inline mapping entry like '- phrase: foo'
            is_mapping_item = False
            try:
                k, v = _split_key_value(after_dash)
                is_mapping_item = True
            except ValueError:
                k, v = "", None

            if is_mapping_item:
                item_dict: Dict[str, Any] = {}
                item_indent = list_indent + 2
                if v is not None:
                    item_dict[k] = _parse_scalar(v)
                    idx += 1
                else:
                    idx += 1
                    if idx < len(tokens) and tokens[idx][0] > item_indent:
                        nested_val, idx = _parse_block(idx, tokens[idx][0])
                        item_dict[k] = nested_val
                    else:
                        item_dict[k] = None
                # Consume any sibling keys indented under this list item
                while idx < len(tokens) and tokens[idx][0] >= item_indent:
                    sub_indent, sub_content = tokens[idx]
                    if sub_indent == list_indent and (
                        sub_content.startswith("- ") or sub_content == "-"
                    ):
                        break
                    sk, sv = _split_key_value(sub_content)
                    if sv is not None:
                        item_dict[sk] = _parse_scalar(sv)
                        idx += 1
                    else:
                        idx += 1
                        if idx < len(tokens) and tokens[idx][0] > sub_indent:
                            nested_val, idx = _parse_block(idx, tokens[idx][0])
                            item_dict[sk] = nested_val
                        else:
                            item_dict[sk] = None
                items.append(item_dict)
            else:
                items.append(_parse_scalar(after_dash))
                idx += 1

        return items, idx

    def _parse_dict(start_idx: int, dict_indent: int) -> Tuple[Dict[str, Any], int]:
        mapping: Dict[str, Any] = {}
        idx = start_idx
        while idx < len(tokens):
            indent, content = tokens[idx]
            if indent < dict_indent:
                break
            if indent > dict_indent:
                raise ValueError(f"Unexpected indentation at line: {content!r}")
            if content.startswith("- ") or content == "-":
                break
            key, val_str = _split_key_value(content)
            if val_str is not None:
                mapping[key] = _parse_scalar(val_str)
                idx += 1
            else:
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > dict_indent:
                    nested, idx = _parse_block(idx, tokens[idx][0])
                    mapping[key] = nested
                else:
                    mapping[key] = None
        return mapping, idx

    result, _ = _parse_block(0, tokens[0][0])
    return result


def load_yaml_file(path: Path) -> Dict[str, Any]:
    """Load and validate a versioned YAML configuration file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = _simple_yaml_load(text)

    if not isinstance(data, dict):
        raise ValueError(f"Config file {path.name} must parse to a top-level mapping.")
    if not data.get("version"):
        raise ValueError(f"Config file {path.name} is missing a required 'version' field.")
    return data


@lru_cache(maxsize=4)
def load_all_configs(config_dir: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Load all 4 versioned YAML config files and return them keyed by stem name."""
    base = Path(config_dir) if config_dir else CONFIG_DIR
    loaded: Dict[str, Dict[str, Any]] = {}
    for filename in REQUIRED_CONFIG_FILES:
        stem = Path(filename).stem
        loaded[stem] = load_yaml_file(base / filename)
    return loaded


def get_config_versions(config_dir: Optional[str] = None) -> Dict[str, str]:
    """Return a dict mapping each YAML config name to its version string."""
    cfgs = load_all_configs(config_dir)
    return {name: str(cfg.get("version", "unknown")) for name, cfg in cfgs.items()}


def clear_config_cache() -> None:
    """Clear cached YAML configs (useful in tests)."""
    load_all_configs.cache_clear()
