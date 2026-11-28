from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from statsmodels.stats.multitest import multipletests

from dados_abertos_agent.preregistration import sha256


def _recalculate_family_bh(records: list[dict]) -> list[dict]:
    if not records:
        return records

    pvals = [
        float(item.get("p_value_raw", item.get("p_value_adjusted", 1.0)))
        for item in records
    ]
    _, adjusted, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    family_size = len(records)

    updated: list[dict] = []
    for item, adj_p in zip(records, adjusted):
        entry = dict(item)
        entry["p_value_adjusted"] = float(adj_p)
        entry["multiple_testing_family_size"] = family_size
        alpha = float(entry.get("alpha", 0.05))
        if entry.get("evidence") in {"robusto", "replicado"} and entry["p_value_adjusted"] >= alpha:
            entry["evidence"] = "exploratorio"
        updated.append(entry)
    return updated


def record_result(output_dir: str | Path, result: dict, preregistration: dict) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    memory_path = output / "hypothesis_memory.json"
    if memory_path.exists():
        records = json.loads(memory_path.read_text(encoding="utf-8"))
    else:
        records = []

    p_raw = float(result.get("p_value_raw", result["primary"]["p_value"]))
    rep = result.get("replication")
    record = {
        "hypothesis_id": result["hypothesis_id"],
        "question": preregistration["question"],
        "alpha": float(preregistration.get("alpha", 0.05)),
        "evidence": result["evidence"],
        "confirmed": bool(result["adversarial"]["confirmed"]),
        "replicated": bool(rep["replicated"]) if isinstance(rep, dict) else False,
        "p_value_raw": p_raw,
        "p_value_adjusted": float(result["p_value_adjusted"]),
        "multiple_testing_family_size": int(result.get("multiple_testing_family_size", 1)),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "approved": False,
        "approved_by": None,
        "approved_at": None,
        "published": False,
    }
    records = [item for item in records if item["hypothesis_id"] != record["hypothesis_id"]]
    records.append(record)
    records = _recalculate_family_bh(records)

    memory_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in records:
        if item["hypothesis_id"] == record["hypothesis_id"]:
            return item
    return record


def approve_hypothesis(
    output_dir: str | Path,
    hypothesis_id: str,
    reviewer: str,
    *,
    notes: str = "",
    allow_exploratory: bool = False,
) -> dict:
    reviewer_clean = reviewer.strip()
    if not reviewer_clean:
        raise ValueError("O nome do revisor (--reviewer) e obrigatorio para aprovacao.")

    output = Path(output_dir)
    memory_path = output / "hypothesis_memory.json"
    if not memory_path.exists():
        raise FileNotFoundError(f"Memoria de hipoteses nao encontrada em {memory_path}")

    records = json.loads(memory_path.read_text(encoding="utf-8"))
    target_idx = next(
        (idx for idx, item in enumerate(records) if item["hypothesis_id"] == hypothesis_id),
        None,
    )
    if target_idx is None:
        raise KeyError(f"Hipotese nao encontrada na memoria: {hypothesis_id}")

    entry = records[target_idx]
    is_strong = entry.get("evidence") in {"robusto", "replicado"} and bool(entry.get("confirmed"))
    if not is_strong and not allow_exploratory:
        raise ValueError(
            f"Hipotese '{hypothesis_id}' possui selo '{entry.get('evidence')}' "
            f"(confirmado={entry.get('confirmed')}). Use --allow-exploratory para aprovar explicitamente."
        )

    report_path = output / f"{hypothesis_id}.md"
    notebook_path = output / f"{hypothesis_id}.ipynb"
    if not report_path.exists() or not notebook_path.exists():
        raise FileNotFoundError(
            f"Artefatos obrigatorios ausentes para aprovacao: {report_path} e {notebook_path}"
        )

    approved_at = datetime.now(timezone.utc).isoformat()
    approval_record = {
        "hypothesis_id": hypothesis_id,
        "reviewer": reviewer_clean,
        "approved_at": approved_at,
        "notes": notes.strip(),
        "evidence": entry.get("evidence"),
        "adversarial_confirmed": bool(entry.get("confirmed")),
        "allow_exploratory": bool(allow_exploratory),
        "report_sha256": sha256(report_path),
        "notebook_sha256": sha256(notebook_path),
    }

    approvals_path = output / "approvals.json"
    approvals = (
        json.loads(approvals_path.read_text(encoding="utf-8"))
        if approvals_path.exists()
        else []
    )
    approvals.append(approval_record)
    approvals_path.write_text(json.dumps(approvals, ensure_ascii=False, indent=2), encoding="utf-8")

    records[target_idx]["approved"] = True
    records[target_idx]["approved_by"] = reviewer_clean
    records[target_idx]["approved_at"] = approved_at
    records[target_idx]["approval_notes"] = notes.strip()
    memory_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    return approval_record


def negative_report(output_dir: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    memory_path = output / "hypothesis_memory.json"
    records = (
        json.loads(memory_path.read_text(encoding="utf-8"))
        if memory_path.exists()
        else []
    )
    negatives = [
        item
        for item in records
        if not item.get("confirmed") or item.get("evidence") not in {"robusto", "replicado"}
    ]
    lines = [
        "# Relatorio de negativos",
        "",
        "Hipoteses testadas que nao sobreviveram ao criterio robusto ou adversario.",
        "",
        f"Total registradas: {len(records)} | Negativas/nao confirmadas: {len(negatives)}",
        "",
    ]
    if not negatives:
        lines.append("Nenhuma hipotese negativa registrada.")
    else:
        for item in negatives:
            p_raw = item.get("p_value_raw")
            p_raw_text = f", p-bruto={p_raw:.4g}" if p_raw is not None else ""
            family = item.get("multiple_testing_family_size")
            family_text = f", familia-BH={family}" if family is not None else ""
            lines.append(
                f"- **{item['hypothesis_id']}**: {item['question']} "
                f"(evidencia={item['evidence']}, confirmado={item['confirmed']}"
                f"{p_raw_text}, p-ajustado={item['p_value_adjusted']:.4g}{family_text})"
            )
    path = output / "negative-report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
