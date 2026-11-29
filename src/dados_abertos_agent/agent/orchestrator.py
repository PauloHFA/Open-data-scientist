from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dados_abertos_agent.agent.adversarial_llm import run_llm_adversarial_review
from dados_abertos_agent.agent.codegen import generate_and_run_analysis
from dados_abertos_agent.agent.hypothesis_gen import propose_hypotheses
from dados_abertos_agent.agent.queue import InvestigationQueue
from dados_abertos_agent.analysis import run_investigation
from dados_abertos_agent.catalog import write_catalog
from dados_abertos_agent.llm.budget import BudgetExceededError, BudgetTracker
from dados_abertos_agent.llm.providers import LLMProvider, build_provider
from dados_abertos_agent.memory import negative_report, record_result
from dados_abertos_agent.reporting import generate_reports


class AutonomousResearcher:
    """Orquestra o ciclo autonomo completo com fila retomavel, orcamento, sandbox e revisor adversario."""

    def __init__(
        self,
        output_dir: str | Path = "artifacts",
        *,
        primary_llm: LLMProvider | None = None,
        adversarial_llm: LLMProvider | None = None,
        daily_budget_usd: float = 5.0,
        per_investigation_budget_usd: float = 1.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.primary_llm = primary_llm or build_provider("heuristic", role="primary")
        self.adversarial_llm = adversarial_llm or build_provider("heuristic", role="adversarial")
        self.budget = BudgetTracker(
            self.output_dir,
            daily_budget_usd=daily_budget_usd,
            per_investigation_budget_usd=per_investigation_budget_usd,
        )
        self.queue = InvestigationQueue(self.output_dir)

    def propose_and_enqueue(
        self,
        data_path: str | Path,
        *,
        count: int = 3,
        replication_data_path: str | Path | None = None,
        seed: int = 42,
        max_attempts: int = 3,
    ) -> list[dict[str, Any]]:
        catalog = write_catalog(data_path, self.output_dir)
        proposals = propose_hypotheses(
            catalog,
            data_path,
            self.output_dir,
            llm=self.primary_llm,
            budget=self.budget,
            count=count,
            seed=seed,
        )
        enqueued = []
        for prereg in proposals:
            job = self.queue.enqueue(
                prereg,
                data_path,
                replication_data_path=replication_data_path,
                seed=seed,
                max_attempts=max_attempts,
            )
            enqueued.append(job)
        return enqueued

    def process_queue(
        self,
        *,
        max_jobs: int | None = None,
        max_attempts: int = 3,
        sandbox_mode: str = "docker",
        with_codegen: bool = False,
        period_col: str = "ano",
        resume_paused: bool = False,
    ) -> dict[str, Any]:
        if resume_paused:
            self.queue.requeue_paused()

        processed: list[dict[str, Any]] = []
        budget_paused = False

        while max_jobs is None or len(processed) < max_jobs:
            job = self.queue.next_resumable(include_budget_paused=False)
            if job is None:
                break

            hid = str(job["hypothesis_id"])
            data_path = Path(job["data_path"])
            rep_path = job["replication_data_path"]
            seed = int(job["seed"])
            prereg = json.loads(job["preregistration_json"])

            try:
                self.budget.check_budget(hid)
                self.queue.update_stage(hid, status="running", stage="analyzing", increment_attempts=True)

                catalog = write_catalog(data_path, self.output_dir)

                generated_code: str | None = None
                codegen_summary: dict[str, Any] | None = None
                if with_codegen:
                    codegen_summary = generate_and_run_analysis(
                        prereg,
                        catalog,
                        data_path,
                        self.output_dir,
                        llm=self.primary_llm,
                        budget=self.budget,
                        max_attempts=max_attempts,
                        sandbox_mode=sandbox_mode,
                    )
                    script_file = Path(codegen_summary["script_path"])
                    if script_file.exists():
                        generated_code = script_file.read_text(encoding="utf-8")

                result = run_investigation(
                    data_path,
                    hid,
                    self.output_dir,
                    preregistration=prereg,
                    seed=seed,
                    replication_data_path=rep_path,
                    period_col=period_col,
                )
                if codegen_summary is not None:
                    result["codegen"] = codegen_summary

                self.queue.update_stage(hid, status="running", stage="adversarial_review")
                llm_review = run_llm_adversarial_review(
                    prereg,
                    result,
                    adversarial_llm=self.adversarial_llm,
                    primary_model_id=f"{self.primary_llm.provider_name}:{self.primary_llm.model}",
                    budget=self.budget,
                    generated_code=generated_code,
                )
                result["adversarial"]["llm_review"] = llm_review
                result["adversarial"]["confirmed"] = llm_review["final_confirmed"]
                result["adversarial"]["warnings"] = llm_review["warnings"]
                if llm_review["verdict"] == "reprovado":
                    result["adversarial"]["reason"] += (
                        " | Vetado pelo revisor adversario LLM ("
                        + "; ".join(llm_review["critiques"][:2])
                        + ")"
                    )
                result["evidence"] = llm_review["final_evidence"]

                memory_entry = record_result(self.output_dir, result, prereg)
                result["p_value_adjusted"] = memory_entry["p_value_adjusted"]
                result["multiple_testing_family_size"] = memory_entry["multiple_testing_family_size"]
                result["evidence"] = memory_entry["evidence"]

                (self.output_dir / f"{hid}-result.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                generate_reports(data_path, result, prereg, catalog, self.output_dir)
                cost = self.budget.investigation_cost_usd(hid)
                self.queue.mark_completed(
                    hid,
                    evidence=result["evidence"],
                    adversarial_confirmed=bool(result["adversarial"]["confirmed"]),
                    cost_usd=cost,
                )
                processed.append(
                    {
                        "hypothesis_id": hid,
                        "status": "completed",
                        "evidence": result["evidence"],
                        "adversarial_confirmed": bool(result["adversarial"]["confirmed"]),
                        "cost_usd": cost,
                    }
                )
            except BudgetExceededError as exc:
                cost = self.budget.investigation_cost_usd(hid)
                self.queue.mark_budget_paused(hid, str(exc), cost_usd=cost)
                budget_paused = True
                processed.append(
                    {"hypothesis_id": hid, "status": "budget_paused", "error": str(exc), "cost_usd": cost}
                )
                break
            except Exception as exc:
                cost = self.budget.investigation_cost_usd(hid)
                self.queue.mark_failed(hid, str(exc), cost_usd=cost)
                processed.append(
                    {"hypothesis_id": hid, "status": "failed", "error": str(exc), "cost_usd": cost}
                )

        negative_report(self.output_dir)
        return {
            "processed": processed,
            "budget_paused": budget_paused,
            "queue_stats": self.queue.stats(),
            "budget_summary": self.budget.summary(),
        }
