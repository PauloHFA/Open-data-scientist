from __future__ import annotations

import json
import re
from typing import Any

from dados_abertos_agent.llm.budget import BudgetTracker
from dados_abertos_agent.llm.providers import LLMProvider

ADVERSARIAL_SYSTEM_PROMPT = (
    "Voce e um revisor adversario independente (preferencialmente um segundo modelo distinto). "
    "Seu objetivo e tentar refutar o achado: procurar variavel omitida, causalidade reversa, "
    "falacia ecologica, erro de codigo ou exagero na evidencia. Voce pode reprovar ou rebaixar "
    "a evidencia, mas NUNCA promover um resultado que falhou nos testes deterministicos. "
    "Responda em JSON com: verdict ('confirmado'|'ressalvas'|'reprovado'), critiques (lista), "
    "omitted_variables (lista), reverse_causality_notes (texto), ecological_fallacy_ok (bool), "
    "recommended_evidence_cap ('exploratorio'|'robusto'|'replicado')."
)

_EVIDENCE_RANK = {"exploratorio": 0, "robusto": 1, "replicado": 2}


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return {
            "verdict": "ressalvas",
            "critiques": ["Resposta do revisor LLM fora do formato JSON esperado."],
            "omitted_variables": [],
            "reverse_causality_notes": "",
            "ecological_fallacy_ok": True,
            "recommended_evidence_cap": "exploratorio",
        }
    return json.loads(cleaned[start : end + 1])


def run_llm_adversarial_review(
    preregistration: dict[str, Any],
    result: dict[str, Any],
    *,
    adversarial_llm: LLMProvider,
    primary_model_id: str,
    budget: BudgetTracker,
    generated_code: str | None = None,
) -> dict[str, Any]:
    """Executa critica adversaria via segundo modelo com poder exclusivo de veto/rebaixamento."""
    hid = str(preregistration["hypothesis_id"])
    reviewer_model_id = f"{adversarial_llm.provider_name}:{adversarial_llm.model}"
    distinct_from_primary = reviewer_model_id != primary_model_id

    budget.check_budget(hid)
    review_context = {
        "hypothesis_id": hid,
        "question": preregistration["question"],
        "exposure": preregistration["exposure"],
        "expected_direction": preregistration.get("expected_direction"),
        "evidence": result["evidence"],
        "n": result["primary"]["n"],
        "coefficient": result["primary"]["coefficient"],
        "p_value_raw": result["p_value_raw"],
        "p_value_adjusted": result["p_value_adjusted"],
        "deterministic_confirmed": result["adversarial"]["confirmed"],
        "deterministic_reason": result["adversarial"]["reason"],
        "max_vif": result["adversarial"].get("max_vif"),
        "warnings": result["adversarial"].get("warnings", []),
        "replication": result.get("replication"),
        "code_excerpt": (generated_code or "")[:1500],
    }

    user_prompt = (
        "Revise criticamente esta investigacao e tente refuta-la.\n"
        f"REVIEW_JSON: {json.dumps(review_context, ensure_ascii=False)}"
    )
    response = adversarial_llm.complete(
        ADVERSARIAL_SYSTEM_PROMPT,
        user_prompt,
        json_mode=True,
        temperature=0.1,
    )
    budget.record(hid, "adversarial_llm_review", response)

    parsed = _parse_json(response.text)
    verdict = str(parsed.get("verdict") or "ressalvas").strip().lower()
    if verdict not in {"confirmado", "ressalvas", "reprovado"}:
        verdict = "ressalvas"

    cap = str(parsed.get("recommended_evidence_cap") or result["evidence"]).strip().lower()
    if cap not in _EVIDENCE_RANK:
        cap = "exploratorio"

    # Strict downgrade-only rule: LLM reviewer can veto or cap evidence, never upgrade!
    current_evidence = result["evidence"]
    final_evidence = (
        cap if _EVIDENCE_RANK[cap] < _EVIDENCE_RANK.get(current_evidence, 0) else current_evidence
    )
    if verdict == "reprovado":
        final_evidence = "exploratorio"

    final_confirmed = bool(result["adversarial"]["confirmed"]) and (verdict != "reprovado")

    warnings = list(result["adversarial"].get("warnings", []))
    if not distinct_from_primary:
        warnings.append(
            f"Revisor adversario usou o mesmo modelo do analista primario ({reviewer_model_id}); "
            "recomenda-se um segundo modelo distinto."
        )

    return {
        "reviewer_model": reviewer_model_id,
        "distinct_from_primary": distinct_from_primary,
        "verdict": verdict,
        "critiques": list(parsed.get("critiques") or []),
        "omitted_variables": list(parsed.get("omitted_variables") or []),
        "reverse_causality_notes": str(parsed.get("reverse_causality_notes") or ""),
        "ecological_fallacy_ok": bool(parsed.get("ecological_fallacy_ok", True)),
        "recommended_evidence_cap": cap,
        "final_evidence": final_evidence,
        "final_confirmed": final_confirmed,
        "warnings": warnings,
    }
