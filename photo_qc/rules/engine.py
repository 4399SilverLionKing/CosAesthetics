from __future__ import annotations

import operator
from pathlib import Path
from typing import Any

import yaml


RULES_PATH = Path(__file__).resolve().parent / "default_rules.yaml"
OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def _get_metric_value(metrics: dict, metric_path: str) -> Any:
    current: Any = metrics
    for part in metric_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


class RuleEngine:
    def __init__(self, rules_path: Path = RULES_PATH) -> None:
        self.rules_path = rules_path
        self.rules = self._load_rules()

    def _load_rules(self) -> dict:
        if not self.rules_path.exists():
            return {}
        data = yaml.safe_load(self.rules_path.read_text(encoding="utf-8"))
        return data or {}

    def evaluate(self, metrics: dict) -> list[dict]:
        findings = []
        for rule_id, rule in self.rules.items():
            metric_path = rule["metric_path"]
            value = _get_metric_value(metrics, metric_path)
            if value is None:
                continue

            op_symbol = rule["operator"]
            if op_symbol not in OPERATORS:
                raise ValueError(f"Unsupported rule operator: {op_symbol}")

            threshold = rule["threshold"]
            if OPERATORS[op_symbol](value, threshold):
                findings.append(
                    {
                        "id": rule_id,
                        "metric_path": metric_path,
                        "value": value,
                        "operator": op_symbol,
                        "threshold": threshold,
                        "severity": rule["severity"],
                        "message": rule["message"],
                    }
                )

        return findings
