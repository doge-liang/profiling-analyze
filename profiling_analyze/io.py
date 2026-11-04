"""Validation for the Ascend trace export used by these analyses."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
from .json_stream import trace_records


def validate_event(index, event):
    if not isinstance(event, dict):
        raise ValueError(f"trace event {index}: expected object")
    if event.get("ph") not in ("X", "s", "f", "t"):
        return
    required = {"name", "ts", "pid", "tid"}
    if event["ph"] == "X":
        required.add("dur")
    elif event.get("cat") == "async_npu" and "id2" not in event:
        required.add("id")
    if not required <= event.keys():
        raise ValueError(f"trace event {index}: missing {sorted(required - event.keys())}")
    if not isinstance(event["name"], str) or not isinstance(event.get("args", {}), dict):
        raise ValueError(f"trace event {index}: name/args must be string/object")
    for field in ("ts", "dur") if event["ph"] == "X" else ("ts",):
        try:
            value = Decimal(str(event[field]))
        except InvalidOperation as exc:
            raise ValueError(f"trace event {index}: invalid {field}") from exc
        if not value.is_finite() or (field == "dur" and value < 0):
            raise ValueError(f"trace event {index}: invalid {field}")


def iter_trace(path: Path, *, chunk_size=65536):
    with Path(path).open(encoding='utf-8-sig') as handle:
        for index, event, _ in trace_records(handle, chunk_size=chunk_size):
            validate_event(index, event)
            yield event


def load_trace(path: Path) -> list[dict]:
    """Compatibility list API. CLI uses TraceIndex for disk-backed access."""
    return list(iter_trace(path))
