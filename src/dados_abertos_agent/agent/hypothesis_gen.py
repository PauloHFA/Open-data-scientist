from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from dados_abertos_agent.llm.budget import BudgetTracker
from dados_abertos_agent.llm.providers import LLMProvider
from dados_abertos_agent.preregistration import create_custom_preregistration

_RESERVED_NON_EXPOSURES = {
    "ano",
    "municipio",
    "uf",
    "cod_ibge",
    "cod_ibge_6",
    "cod_ibge_7",
    "populacao",
    "dengue_casos",
    "dengue_rate",
    "dengue_rate_eb",
    "small_number_suppressed",
}

HYPOTHESIS_SYSTEM_PROMPT = (
    "Voce e um cientista de dados focado em propor hipoteses ecologicas pre-registradas "
    "em dados publicos municipais. Nunca sugira conclusao causal ou clinica. "
    "Responda estritamente em JSON com a chave 'hypotheses' contendo uma lista de objetos "
    "com: hypothesis_id, question, exposure, outcome, expected_direction (-1 ou 1), alpha, rationale."
)


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Resposta do LLM nao contem objeto JSON valido.")
    return json.loads(cleaned[start : end + 1])


def _load_tested_state(output_dir: Path) -> tuple[set[str], set[str]]:
    tested_ids: set[str] = set()
    tested_exposures: set[str] = set()
    memory_path = output_dir / "hypothesis_memory.json"
    if memory_path.exists():
        for item in json.loads(memory_path.read_text(encoding="utf-8")):
            hid = item.get("hypothesis_id")
            if hid:
                tested_ids.add(str(hid))
                prereg_file = output_dir / f"{hid}.json"
                if prereg_file.exists():
                    prereg = json.loads(prereg_file.read_text(encoding="utf-8"))
                    if prereg.get("exposure"):
                        tested_exposures.add(str(prereg["exposure"]))
    return tested_ids, tested_exposures


def propose_hypotheses(
    catalog: dict[str, Any],
    data_path: str | Path,
    output_dir: str | Path,
    *,
    llm: LLMProvider,
    budget: BudgetTracker,
    count: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Propoe novas hipoteses validas a partir do catalogo evitando repeticoes da memoria."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tested_ids, tested_exposures = _load_tested_state(out)
    numeric_cols = list((catalog.get("numeric_summary") or {}).keys())
    if not numeric_cols:
        numeric_cols = [
            col
            for col, dtype in (catalog.get("types") or {}).items()
            if any(tok in str(dtype).lower() for tok in ("int", "float", "double"))
        ]

    candidates = [col for col in numeric_cols if col not in _RESERVED_NON_EXPOSURES]
    if not candidates:
        return []

    budget.check_budget("_proposal")
    context = {
        "source": catalog.get("source"),
        "rows": catalog.get("rows"),
        "period": catalog.get("period"),
        "candidate_exposures": candidates,
        "tested_hypothesis_ids": sorted(tested_ids),
        "tested_exposures": sorted(tested_exposures),
        "count": int(count),
    }
    user_prompt = (
        "Gere ate 'count' hipoteses pre-registradas ineditas usando exclusivamente variaveis "
        "listadas em candidate_exposures e evitando qualquer exposicao ou hypothesis_id ja testado.\n"
        f"CONTEXT_JSON: {json.dumps(context, ensure_ascii=False)}"
    )

    response = llm.complete(HYPOTHESIS_SYSTEM_PROMPT, user_prompt, json_mode=True, temperature=0.2)
    budget.record("_proposal", "propose_hypotheses", response)

    payload = _extract_json_object(response.text)
    raw_items = payload.get("hypotheses") or []

    preregistered: list[dict[str, Any]] = []
    seen_ids = set(tested_ids)
    seen_exposures = set(tested_exposures)

    for item in raw_items:
        exposure = str(item.get("exposure") or "").strip()
        if exposure not in candidates or exposure in seen_exposures:
            continue
        raw_id = str(item.get("hypothesis_id") or f"dengue_{exposure}").strip().lower()
        hid = re.sub(r"[^a-z0-9_]+", "_", raw_id).strip("_")
        if not hid or hid in seen_ids:
            continue
        direction = item.get("expected_direction")
        if direction not in (-1, 1):
            continue

        spec = {
            "hypothesis_id": hid,
            "question": str(item.get("question") or f"Existe associacao entre {exposure} e dengue?").strip(),
            "exposure": exposure,
            "outcome": "dengue_rate",
            "expected_direction": int(direction),
            "alpha": float(item.get("alpha", 0.05)),
            "rationale": str(item.get("rationale") or "").strip(),
            "proposed_by": f"{llm.provider_name}:{llm.model}",
        }
        record = create_custom_preregistration(spec, data_path, out, seed=seed, overwrite=False)
        preregistered.append(record)
        seen_ids.add(hid)
        seen_exposures.add(exposure)
        if len(preregistered) >= count:
            break

    return preregistered
