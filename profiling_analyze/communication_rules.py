"""Validated, ordered communication rules for the existing Ascend trace schema."""
import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path


CATEGORIES = ("device_collective", "fused_communication", "host_gloo", "device_copy_unknown", "host_collective_candidate")
COMMUNICATION = frozenset(CATEGORIES[:3])
COLLECTIVE = re.compile(r"all[_ -]?(?:to[_ -]?all|gather|reduce)|reduce[_ -]?scatter|hccl|hcom", re.I)
COMPUTE_RULE_ID = "builtin.compute"
CORE_TYPES = ("AI_CORE", "AI_VECTOR", "MIX_A", "AIC", "AIV")
BUILTIN_RULES = (
    {"id": "builtin.moe", "category": "fused_communication", "domain": "device", "lowercase": True, "match": {"op": "regex", "value": r"(?s)(?=.*moedistribute)(?=.*(?:dispatch|combine))"}},
    {"id": "builtin.collective", "category": "device_collective", "domain": "device", "match": {"op": "regex", "value": "(?i)" + COLLECTIVE.pattern}},
    {"id": "builtin.point_to_point", "category": "device_collective", "domain": "device", "lowercase": True, "match": {"op": "regex", "value": r"\A(?:broadcast|send|recv|receive)(?:_\d+)?\Z"}},
    {"id": "builtin.memcpy", "category": "device_copy_unknown", "domain": "device", "lowercase": True, "match": {"op": "regex", "value": "memcpy"}},
    {"id": "builtin.gloo", "category": "host_gloo", "domain": "legacy_host", "lowercase": True, "match": {"op": "prefix", "value": "gloo:"}},
    {"id": "builtin.host_candidate", "category": "host_collective_candidate", "domain": "legacy_host", "match": {"op": "regex", "value": "(?i:" + COLLECTIVE.pattern + r")|: (?:broadcast|send|recv)$"}, "cats": ["python_function", "cpu_op"]},
)
BUILTIN_IDS = frozenset(rule["id"] for rule in BUILTIN_RULES)


def _require(condition, message):
    if not condition:
        raise ValueError("Communication config: " + message)


def _fields(value, allowed, required, label):
    _require(isinstance(value, dict), label + " must be an object")
    _require(not (value.keys() - allowed), label + " has unknown fields")
    _require(not (required - value.keys()), label + " has missing fields")


def _string_list(value, allowed, label):
    _require(isinstance(value, list), label + " must be an array")
    _require(all(isinstance(item, str) and item in allowed for item in value), label + " has unknown values")
    _require(len(value) == len(set(value)), label + " has duplicates")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON field: " + key)
        result[key] = value
    return result


@dataclass(frozen=True)
class Match:
    category: str | None
    matched_rule_id: str = ""
    rule_source: str = ""
    exclusion_reason: str = ""


class CommunicationConfig:
    def __init__(self, data):
        fields = {"schema_version", "base_profile", "include_categories", "disable_rules", "rules"}
        _fields(data, fields, {"schema_version", "base_profile"}, "root")
        _require(type(data["schema_version"]) is int and data["schema_version"] == 1, "schema_version must be integer 1")
        _require(data["base_profile"] == "ascend_default", "unknown base_profile")
        included = data.get("include_categories", list(CATEGORIES[:3]))
        disabled = data.get("disable_rules", [])
        rules = data.get("rules", [])
        _string_list(included, CATEGORIES, "include_categories")
        _string_list(disabled, BUILTIN_IDS, "disable_rules")
        _require(isinstance(rules, list), "rules must be an array")
        ids = set(BUILTIN_IDS) | {COMPUTE_RULE_ID}
        for rule in rules:
            _fields(rule, {"id", "category", "domain", "match"}, {"id", "category", "domain", "match"}, "rule")
            rule_id = rule["id"]
            _require(isinstance(rule_id, str) and bool(rule_id.strip()), "rule id must be nonempty")
            _require(rule_id not in ids, "duplicate/reserved rule id: " + rule_id)
            ids.add(rule_id)
            _require(rule["category"] in CATEGORIES, "unknown category")
            _require(rule["domain"] in ("device", "host"), "domain must be device or host")
            match = rule["match"]
            _fields(match, {"op", "value"}, {"op", "value"}, "match")
            _require(match["op"] in ("exact", "prefix", "regex"), "unknown match operation")
            _require(isinstance(match["value"], str) and bool(match["value"]), "match value must be a nonempty string")
            if match["op"] == "regex":
                try:
                    re.compile(match["value"])
                except re.error as exc:
                    raise ValueError(f"Communication config: invalid regex in {rule_id}: {exc}") from exc
        self.include_categories = frozenset(included)
        self._snapshot = {
            "schema_version": 1, "base_profile": "ascend_default",
            "include_categories": [category for category in CATEGORIES if category in included],
            "disable_rules": sorted(disabled), "rules": deepcopy(rules),
            "builtin_rules": deepcopy([rule for rule in BUILTIN_RULES if rule["id"] not in disabled]),
            "compute_fallback": {"id": COMPUTE_RULE_ID, "domain": "device", "task_type_contains": list(CORE_TYPES)},
            "semantics_version": 1,
            "semantics": "first_match; custom case-sensitive exact/prefix or regex search; legacy_host excludes device core tasks; category exclusion never falls through",
        }
        self._rules = []
        for source, definitions in (("user", rules), ("builtin", self._snapshot["builtin_rules"])):
            for definition in definitions:
                rule = deepcopy(definition)
                pattern = re.compile(rule["match"]["value"]) if rule["match"]["op"] == "regex" else None
                self._rules.append((source, rule, pattern))
        canonical = json.dumps(self._snapshot, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        self.config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def snapshot(self):
        return deepcopy(self._snapshot)

    @property
    def rule_ids(self):
        return [rule["id"] for _, rule, _ in self._rules] + [COMPUTE_RULE_ID]

    def match(self, event):
        name = event.get("name", "")
        args = event.get("args", {})
        device = "Physic Stream Id" in args
        compute = device and any(core in str(args.get("Task Type", "")) for core in CORE_TYPES)
        for source, rule, pattern in self._rules:
            domain = rule["domain"]
            if (domain == "device" and not device) or (domain == "host" and device) or (domain == "legacy_host" and compute):
                continue
            if "cats" in rule and event.get("cat") not in rule["cats"]:
                continue
            operation, value = rule["match"]["op"], rule["match"]["value"]
            subject = name.lower() if rule.get("lowercase") else name
            matched = subject == value if operation == "exact" else subject.startswith(value) if operation == "prefix" else pattern.search(subject) is not None
            if matched:
                category = rule["category"]
                reason = "" if category in self.include_categories else "category_not_included"
                return Match(category, rule["id"], source, reason)
        if compute:
            return Match("compute", COMPUTE_RULE_ID, "fallback", "independent_compute")
        return Match(None, exclusion_reason="unclassified")


DEFAULT_CONFIG = CommunicationConfig({"schema_version": 1, "base_profile": "ascend_default"})


def load_config(value=None):
    """Accept None, a validated configuration, a JSON path, or a configuration dict."""
    if value is None:
        return DEFAULT_CONFIG
    if isinstance(value, CommunicationConfig):
        return value
    if isinstance(value, (str, Path)):
        with Path(value).open(encoding="utf-8-sig") as handle:
            value = json.load(handle, object_pairs_hook=_unique_object)
    return CommunicationConfig(value)
