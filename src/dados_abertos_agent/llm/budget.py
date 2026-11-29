from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dados_abertos_agent.llm.providers import LLMResponse


class BudgetExceededError(RuntimeError):
    """Levantada quando o orcamento diario ou por investigacao e atingido."""


class BudgetTracker:
    """Rastreia tokens e custo USD em disco e aplica tetos diario e por investigacao."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        daily_budget_usd: float = 5.0,
        per_investigation_budget_usd: float = 1.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.output_dir / "budget_ledger.json"
        self.daily_budget_usd = float(daily_budget_usd)
        self.per_investigation_budget_usd = float(per_investigation_budget_usd)

    def _load(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        return json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def _save(self, entries: list[dict[str, Any]]) -> None:
        self.ledger_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")

    def _today_utc(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def today_cost_usd(self) -> float:
        today = self._today_utc()
        return round(
            sum(float(e["cost_usd"]) for e in self._load() if str(e.get("timestamp", "")).startswith(today)),
            6,
        )

    def investigation_cost_usd(self, investigation_id: str) -> float:
        return round(
            sum(float(e["cost_usd"]) for e in self._load() if e.get("investigation_id") == investigation_id),
            6,
        )

    def check_budget(self, investigation_id: str) -> None:
        daily = self.today_cost_usd()
        if daily >= self.daily_budget_usd:
            raise BudgetExceededError(
                f"Orcamento diario atingido (${daily:.4f} >= ${self.daily_budget_usd:.4f})."
            )
        inv = self.investigation_cost_usd(investigation_id)
        if inv >= self.per_investigation_budget_usd:
            raise BudgetExceededError(
                f"Orcamento da investigacao '{investigation_id}' atingido "
                f"(${inv:.4f} >= ${self.per_investigation_budget_usd:.4f})."
            )

    def record(self, investigation_id: str, stage: str, response: LLMResponse) -> dict[str, Any]:
        entries = self._load()
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "investigation_id": investigation_id,
            "stage": stage,
            "provider": response.provider,
            "model": response.model,
            "input_tokens": int(response.input_tokens),
            "output_tokens": int(response.output_tokens),
            "total_tokens": int(response.input_tokens + response.output_tokens),
            "cost_usd": float(response.cost_usd),
            "latency_ms": float(response.latency_ms),
        }
        entries.append(entry)
        self._save(entries)
        return entry

    def summary(self) -> dict[str, Any]:
        entries = self._load()
        total_cost = round(sum(float(e["cost_usd"]) for e in entries), 6)
        total_tokens = int(sum(int(e["total_tokens"]) for e in entries))
        inv_ids = {e["investigation_id"] for e in entries if e.get("investigation_id") and e["investigation_id"] != "_proposal"}
        avg_cost = round(total_cost / len(inv_ids), 6) if inv_ids else 0.0
        return {
            "calls": len(entries),
            "investigations_tracked": len(inv_ids),
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "today_cost_usd": self.today_cost_usd(),
            "daily_budget_usd": self.daily_budget_usd,
            "per_investigation_budget_usd": self.per_investigation_budget_usd,
            "avg_cost_per_investigation_usd": avg_cost,
        }
