"""In-memory query metrics tracker for the /metrics endpoint."""
from collections import Counter
from threading import Lock
from typing import List

import structlog

from config.settings import settings

log = structlog.get_logger()


class MetricsTracker:
    """Records each query's outcome and computes summary statistics on demand."""

    def __init__(self):
        self._records: List[dict] = []
        self._lock = Lock()

    def record(self, result: dict) -> None:
        entry = {
            "strategy": result.get("strategy_used", "unknown"),
            "confidence": float(result.get("confidence", 0.0)),
            "latency_ms": float(result.get("latency_ms", 0.0)),
            "retry_count": int(result.get("retry_count", 0)),
            "grounded": bool(result.get("grounded", False)),
            "gave_up": bool(result.get("gave_up", False)),
        }
        with self._lock:
            self._records.append(entry)

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)

        total = len(records)
        if total == 0:
            return {
                "total_queries": 0,
                "avg_confidence": 0.0,
                "avg_latency_ms": 0.0,
                "avg_retry_count": 0.0,
                "strategy_breakdown": {},
                "low_confidence_rate": 0.0,
                "grounded_rate": 0.0,
                "gave_up_rate": 0.0,
            }

        threshold = settings.confidence_threshold
        below = sum(1 for r in records if r["confidence"] < threshold)
        grounded = sum(1 for r in records if r["grounded"])
        gave_up = sum(1 for r in records if r["gave_up"])

        return {
            "total_queries": total,
            "avg_confidence": round(sum(r["confidence"] for r in records) / total, 4),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in records) / total, 1),
            "avg_retry_count": round(sum(r["retry_count"] for r in records) / total, 2),
            "strategy_breakdown": dict(Counter(r["strategy"] for r in records)),
            "low_confidence_rate": round(below / total, 4),
            "grounded_rate": round(grounded / total, 4),
            "gave_up_rate": round(gave_up / total, 4),
        }

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
