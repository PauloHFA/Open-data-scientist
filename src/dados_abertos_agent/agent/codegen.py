from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dados_abertos_agent.llm.budget import BudgetTracker
from dados_abertos_agent.llm.providers import LLMProvider
from dados_abertos_agent.sandbox import UnsafeCodeError, execute_script_in_sandbox

CODEGEN_SYSTEM_PROMPT = (
    "Voce e um engenheiro de dados escrevendo codigo Python reproduzivel para analise estatistica "
    "de dados publicos em sandbox sem rede. Leia AGENT_DATA_PATH, suprima contagens < 10, "
    "grave um JSON estruturado em AGENT_OUTPUT_JSON com n, coefficient, p_value_hc3 e r_squared. "
    "Nunca use rede, subprocess ou eval/exec. Responda em JSON com as chaves 'code' e 'notes'."
)


def _extract_code_payload(text: str) -> tuple[str, str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json|python)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if "code" in obj:
                return str(obj["code"]), str(obj.get("notes") or "")
        except json.JSONDecodeError:
            pass
    return cleaned, ""


def generate_and_run_analysis(
    preregistration: dict[str, Any],
    catalog: dict[str, Any],
    data_path: str | Path,
    output_dir: str | Path,
    *,
    llm: LLMProvider,
    budget: BudgetTracker,
    max_attempts: int = 3,
    sandbox_mode: str = "docker",
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Gera codigo de analise, executa no sandbox e depura com limite rigido de tentativas."""
    if max_attempts < 1:
        raise ValueError("max_attempts deve ser >= 1.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    hid = str(preregistration["hypothesis_id"])
    output_filename = f"{hid}-agent-output.json"
    output_json_path = out / output_filename

    attempts_log: list[dict[str, Any]] = []
    last_error = ""
    last_code = ""
    succeeded = False
    parsed_output: dict[str, Any] | None = None

    spec_context = {
        "hypothesis_id": hid,
        "question": preregistration["question"],
        "exposure": preregistration["exposure"],
        "outcome": preregistration["outcome"],
        "columns": list((catalog.get("types") or {}).keys()),
    }

    for attempt in range(1, int(max_attempts) + 1):
        budget.check_budget(hid)
        if attempt == 1:
            user_prompt = (
                "Escreva o script Python para testar a hipotese pre-registrada abaixo.\n"
                f"SPEC_JSON: {json.dumps(spec_context, ensure_ascii=False)}"
            )
        else:
            user_prompt = (
                f"A tentativa anterior ({attempt - 1}) falhou no sandbox com o erro:\n{last_error}\n\n"
                f"Codigo anterior:\n{last_code}\n\n"
                "Corrija o codigo mantendo supressao < 10 e gravacao em AGENT_OUTPUT_JSON.\n"
                f"SPEC_JSON: {json.dumps(spec_context, ensure_ascii=False)}"
            )

        response = llm.complete(CODEGEN_SYSTEM_PROMPT, user_prompt, json_mode=True, temperature=0.1)
        budget.record(hid, f"codegen_attempt_{attempt}", response)
        code, notes = _extract_code_payload(response.text)
        last_code = code
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()

        if output_json_path.exists():
            output_json_path.unlink()

        entry: dict[str, Any] = {
            "attempt": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": f"{llm.provider_name}:{llm.model}",
            "code_sha256": code_sha,
            "notes": notes,
            "sandbox_mode": sandbox_mode,
        }

        try:
            exec_res = execute_script_in_sandbox(
                code,
                data_path,
                out,
                output_filename=output_filename,
                mode=sandbox_mode,
                timeout_seconds=timeout_seconds,
            )
            entry["exit_code"] = exec_res.exit_code
            entry["duration_ms"] = exec_res.duration_ms
            entry["timed_out"] = exec_res.timed_out
            entry["stderr_excerpt"] = exec_res.stderr[:500]

            if exec_res.exit_code == 0 and output_json_path.exists():
                parsed_output = json.loads(output_json_path.read_text(encoding="utf-8"))
                entry["status"] = "succeeded"
                attempts_log.append(entry)
                succeeded = True
                break
            else:
                last_error = (
                    exec_res.stderr.strip()
                    or f"Script terminou com codigo {exec_res.exit_code} sem gerar {output_filename}."
                )
                entry["status"] = "failed"
                entry["error"] = last_error[:500]
        except UnsafeCodeError as exc:
            last_error = str(exc)
            entry["exit_code"] = -1
            entry["status"] = "blocked_ast"
            entry["error"] = last_error

        attempts_log.append(entry)

    script_archive = out / f"{hid}-generated.py"
    if last_code:
        script_archive.write_text(last_code, encoding="utf-8")

    summary = {
        "hypothesis_id": hid,
        "succeeded": succeeded,
        "attempts_used": len(attempts_log),
        "max_attempts": int(max_attempts),
        "sandbox_mode": sandbox_mode,
        "script_path": str(script_archive),
        "output": parsed_output,
        "attempts": attempts_log,
    }
    log_path = out / f"{hid}-execution-log.json"
    log_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
