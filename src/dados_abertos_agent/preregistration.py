from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HYPOTHESES = {
    "dengue_saneamento": {
        "question": "Municipios com menor cobertura de saneamento apresentam maior taxa de dengue?",
        "exposure": "saneamento",
        "outcome": "dengue_rate",
        "method": "OLS da taxa por 100 mil com ajuste condicional para renda e log(populacao)",
        "alpha": 0.05,
        "expected_direction": -1,
    },
    "dengue_clima": {
        "question": "Municipios com maior temperatura apresentam maior taxa de dengue?",
        "exposure": "temperatura",
        "outcome": "dengue_rate",
        "method": "OLS da taxa por 100 mil com ajuste condicional para renda e log(populacao)",
        "alpha": 0.05,
        "expected_direction": 1,
    },
}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spec_digest(spec: dict) -> str:
    canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def create_custom_preregistration(
    hypothesis_spec: dict[str, Any],
    data_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Cria pre-registro imutavel a partir de uma hipotese estruturada (estatica ou proposta por LLM)."""
    required = {"hypothesis_id", "question", "exposure"}
    missing = required.difference(hypothesis_spec.keys())
    if missing:
        raise ValueError(f"Campos obrigatorios ausentes no pre-registro: {sorted(missing)}")

    name = str(hypothesis_spec["hypothesis_id"]).strip()
    if not name:
        raise ValueError("hypothesis_id nao pode ser vazio.")

    expected_dir = hypothesis_spec.get("expected_direction")
    if expected_dir not in (-1, 1):
        raise ValueError(f"expected_direction deve ser -1 ou 1 (recebido: {expected_dir!r})")

    alpha = float(hypothesis_spec.get("alpha", 0.05))
    if not (0.0 < alpha <= 0.1):
        raise ValueError(f"Nivel alpha invalido no pre-registro: {alpha}")

    spec = {
        "hypothesis_id": name,
        "data_sha256": sha256(data_path),
        "seed": int(seed),
        "multiple_testing": "Benjamini-Hochberg",
        "sensitivity": "Excluir municipios acima do percentil 95 da taxa",
        "rate_smoothing": "Empirical Bayes (Marshall) para taxas em municipios pequenos",
        "small_numbers_rule": "Suprimir contagens absolutas menores que 10",
        "human_approval_required": True,
        "question": str(hypothesis_spec["question"]).strip(),
        "exposure": str(hypothesis_spec["exposure"]).strip(),
        "outcome": str(hypothesis_spec.get("outcome", "dengue_rate")).strip(),
        "method": str(
            hypothesis_spec.get(
                "method",
                "OLS da taxa por 100 mil com ajuste condicional para renda e log(populacao)",
            )
        ).strip(),
        "alpha": alpha,
        "expected_direction": int(expected_dir),
    }
    if hypothesis_spec.get("domain") and str(hypothesis_spec["domain"]).strip().lower() != "dengue":
        spec["domain"] = str(hypothesis_spec["domain"]).strip().lower()
    if hypothesis_spec.get("rationale"):
        spec["rationale"] = str(hypothesis_spec["rationale"]).strip()
    if hypothesis_spec.get("proposed_by"):
        spec["proposed_by"] = str(hypothesis_spec["proposed_by"]).strip()

    digest = _spec_digest(spec)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.json"

    if path.exists() and not overwrite:
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing_digest = existing.get("spec_sha256")
        if existing_digest == digest:
            return existing
        raise FileExistsError(
            f"Pre-registro imutavel ja existe em {path} com especificacao diferente. "
            "Use --overwrite-prereg apenas para um novo ciclo controlado."
        )

    record = {
        **spec,
        "spec_sha256": digest,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "immutable": True,
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def create_preregistration(
    name: str,
    data_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    if name not in HYPOTHESES:
        raise ValueError(f"Hipotese desconhecida: {name}")
    return create_custom_preregistration(
        {"hypothesis_id": name, **HYPOTHESES[name]},
        data_path,
        output_dir,
        seed=seed,
        overwrite=overwrite,
    )


def verify_preregistration(preregistration: dict, data_path: str | Path) -> None:
    expected = preregistration.get("data_sha256")
    actual = sha256(data_path)
    if expected != actual:
        raise ValueError(
            "Hash SHA-256 dos dados nao corresponde ao pre-registro: "
            f"esperado={expected}, atual={actual}"
        )
