from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import nbformat as nbf


def execute_notebook(
    notebook_path: str | Path,
    *,
    timeout_seconds: int = 60,
    working_dir: str | Path | None = None,
    save_executed: bool = True,
) -> dict[str, Any]:
    """Executa todas as celulas de codigo de um notebook .ipynb em subprocesso isolado para validar reproducao."""
    nb_path = Path(notebook_path).resolve()
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook nao encontrado: {nb_path}")

    nb = nbf.read(nb_path, as_version=4)
    code_cells = [
        (idx, cell["source"])
        for idx, cell in enumerate(nb.cells)
        if cell.get("cell_type") == "code"
    ]

    cwd = Path(working_dir).resolve() if working_dir is not None else Path.cwd().resolve()

    runner_script = r"""
import contextlib
import io
import json
import os
import sys
import traceback

cells = json.loads(os.environ["NB_CELLS_JSON"])
results = []
namespace = {"__name__": "__main__"}
failed = False

for order, (cell_idx, source) in enumerate(cells, start=1):
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    err_text = None
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            exec(compile(source, f"<cell-{order}>", "exec"), namespace)
    except Exception:
        err_text = traceback.format_exc()
        failed = True
    results.append({
        "cell_index": cell_idx,
        "execution_count": order,
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
        "error": err_text,
    })
    if failed:
        break

with open(os.environ["NB_RESULT_JSON"], "w", encoding="utf-8") as fh:
    json.dump({"ok": not failed, "cells": results}, fh, ensure_ascii=False)
sys.exit(0 if not failed else 1)
"""

    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dados_agent_nb_") as tmpdir:
        runner_file = Path(tmpdir) / "run_nb.py"
        result_file = Path(tmpdir) / "nb_result.json"
        runner_file.write_text(runner_script, encoding="utf-8")

        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "PYTHONPATH"}
        }
        mpl_cache = Path(tempfile.gettempdir()) / "dados_agent_mpl_cache"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        env["HOME"] = tmpdir
        env["MPLBACKEND"] = "Agg"
        env["MPLCONFIGDIR"] = str(mpl_cache)
        env["NB_CELLS_JSON"] = json.dumps(code_cells, ensure_ascii=False)
        env["NB_RESULT_JSON"] = str(result_file)

        try:
            proc = subprocess.run(
                [sys.executable, str(runner_file)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                cwd=str(cwd),
                env=env,
            )
            timed_out = False
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return {
                "notebook": str(nb_path),
                "reproduced": False,
                "cells_executed": 0,
                "total_code_cells": len(code_cells),
                "duration_ms": round(elapsed_ms, 2),
                "timed_out": True,
                "error": f"Timeout executando notebook ({timeout_seconds}s)",
            }

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not result_file.exists():
            return {
                "notebook": str(nb_path),
                "reproduced": False,
                "cells_executed": 0,
                "total_code_cells": len(code_cells),
                "duration_ms": round(elapsed_ms, 2),
                "timed_out": timed_out,
                "error": proc.stderr.strip() or f"Falha ao executar notebook (exit={proc.returncode})",
            }

        payload = json.loads(result_file.read_text(encoding="utf-8"))
        cell_results = payload.get("cells") or []
        first_error = None

        for cres in cell_results:
            cidx = int(cres["cell_index"])
            nb.cells[cidx]["execution_count"] = int(cres["execution_count"])
            outputs = []
            if cres.get("stdout"):
                outputs.append(nbf.v4.new_output("stream", name="stdout", text=cres["stdout"]))
            if cres.get("stderr"):
                outputs.append(nbf.v4.new_output("stream", name="stderr", text=cres["stderr"]))
            if cres.get("error"):
                first_error = cres["error"]
                outputs.append(
                    nbf.v4.new_output(
                        "error",
                        ename="ExecutionError",
                        evalue="Erro na execucao da celula",
                        traceback=cres["error"].splitlines(),
                    )
                )
            nb.cells[cidx]["outputs"] = outputs

        if save_executed:
            nbf.write(nb, nb_path)

        return {
            "notebook": str(nb_path),
            "reproduced": bool(payload.get("ok")),
            "cells_executed": len(cell_results),
            "total_code_cells": len(code_cells),
            "duration_ms": round(elapsed_ms, 2),
            "timed_out": False,
            "error": first_error,
        }
