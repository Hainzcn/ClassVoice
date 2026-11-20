"""结构化输出校验（JSON Schema 的等价实现，零新增依赖）。

项目依赖里没有 ``jsonschema``，而"等价结构化输出校验"只需要覆盖我们用到的
一小撮关键字：``type`` / ``required`` / ``properties`` / ``items`` / ``enum``。
自己写反而更严格——遇到未知关键字直接报错，避免 schema 写了却没人执行。

校验失败统一抛 :class:`SchemaError`，调用方（agent）把它当作一次
provider 调用失败处理：降级回原始声学结果并写进 review_log。
"""

from __future__ import annotations

from typing import Any

from .types import ACTIONS, ISSUE_TYPES, PRIORITIES, SUGGESTED_ACTIONS

_TYPE_MAP = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "number": (int, float),
    "integer": int,
    "null": type(None),
}


class SchemaError(ValueError):
    """LLM 输出不符合既定结构。"""


SCHEMA_FIRST_PASS: dict = {
    "type": "object",
    "required": ["segments"],
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["segment_id", "issue_types", "priority", "suggested_action", "evidence"],
                "properties": {
                    "segment_id": {"type": "string"},
                    "issue_types": {"type": "array", "items": {"type": "string", "enum": list(ISSUE_TYPES)}},
                    "priority": {"type": "string", "enum": list(PRIORITIES)},
                    "suggested_action": {"type": "string", "enum": list(SUGGESTED_ACTIONS)},
                    "evidence": {"type": "string"},
                    "candidate_speakers": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "summary": {"type": "string"},
    },
}

SCHEMA_SECOND_PASS: dict = {
    "type": "object",
    "required": ["segments"],
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["segment_id", "action", "confidence", "reason"],
                "properties": {
                    "segment_id": {"type": "string"},
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                    "speaker": {"type": ["string", "null"]},
                    "split_word_index": {"type": ["integer", "null"]},
                    "original": {"type": "string"},
                    "cleaned": {"type": "string"},
                    "needs_review": {"type": "boolean"},
                },
            },
        },
    },
}


def _check_type(value: Any, expected: Any, path: str, errors: list[str]) -> bool:
    allowed = expected if isinstance(expected, list) else [expected]
    for name in allowed:
        py = _TYPE_MAP.get(name)
        if py is None:
            errors.append(f"{path}: schema 出现未知类型 {name!r}")
            return False
        # bool 是 int 的子类，单独排除，避免 True 被当成整数
        if py is int and isinstance(value, bool):
            continue
        if isinstance(value, py):
            return True
    errors.append(f"{path}: 期望类型 {allowed}，实际 {type(value).__name__}")
    return False


def validate_payload(payload: Any, schema: dict, path: str = "$") -> list[str]:
    """返回错误列表（空列表 = 通过）。"""
    errors: list[str] = []
    _validate(payload, schema, path, errors)
    return errors


def _validate(value: Any, schema: dict, path: str, errors: list[str]) -> None:
    expected = schema.get("type")
    if expected is not None and not _check_type(value, expected, path, errors):
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: 取值 {value!r} 不在允许集合 {schema['enum']} 内")
        return
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: 缺少必填字段 {key!r}")
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                _validate(value[key], sub, f"{path}.{key}", errors)
    elif isinstance(value, list):
        item_schema = schema.get("items")
        if item_schema:
            for i, item in enumerate(value):
                _validate(item, item_schema, f"{path}[{i}]", errors)


def require(payload: Any, schema: dict, stage: str) -> dict:
    """校验失败即抛 :class:`SchemaError`，错误信息带上阶段名便于定位。"""
    errors = validate_payload(payload, schema)
    if errors:
        head = "; ".join(errors[:5])
        more = f"（共 {len(errors)} 处）" if len(errors) > 5 else ""
        raise SchemaError(f"{stage} 输出结构非法: {head}{more}")
    return payload
