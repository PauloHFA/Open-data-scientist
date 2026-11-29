from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SAFE_DOCKER_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOME",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
)

_FORBIDDEN_IMPORTS = {
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "aiohttp",
    "subprocess",
    "ftplib",
    "smtplib",
    "telnetlib",
    "ctypes",
    "multiprocessing",
    "shutil",
    "webbrowser",
    "paramiko",
}

_FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile", "breakpoint"}
_FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "spawnl"),
    ("os", "spawnv"),
    ("os", "execv"),
    ("os", "execl"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
}


class UnsafeCodeError(ValueError):
    """Levantada quando codigo gerado viola politicas estaticas de seguranca."""


@dataclass(frozen=True)
class SandboxExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    mode: str
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _minimal_docker_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key in _SAFE_DOCKER_ENV_KEYS}


def validate_generated_code_ast(code: str) -> None:
    """Inspeciona a AST do codigo gerado bloqueando rede, shell e metaprogramacao insegura."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCodeError(f"Erro de sintaxe no codigo gerado: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    raise UnsafeCodeError(f"Importacao proibida no sandbox: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                raise UnsafeCodeError(f"Importacao proibida no sandbox: '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise UnsafeCodeError(f"Chamada proibida no sandbox: '{node.func.id}()'")
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in _FORBIDDEN_ATTR_CALLS:
                    raise UnsafeCodeError(f"Chamada proibida no sandbox: '{pair[0]}.{pair[1]}()'")


def build_docker_command(
    data_path: str | Path = "data/sample/dengue_municipal.csv",
    hypothesis: str = "dengue_saneamento",
    output_dir: str | Path = "artifacts",
    *,
    image: str = "dados-abertos-agent",
    seed: int = 42,
) -> list[str]:
    source = Path(data_path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--memory",
        "1g",
        "--cpus",
        "1",
        "--pids-limit",
        "128",
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-v",
        f"{source.parent}:/data:ro",
        "-v",
        f"{out}:/output:rw",
        image,
        "investigate",
        f"/data/{source.name}",
        "--hypothesis",
        hypothesis,
        "--output-dir",
        "/output",
        "--seed",
        str(int(seed)),
    ]


def build_script_docker_command(
    script_path: str | Path,
    data_path: str | Path,
    output_dir: str | Path,
    *,
    output_filename: str,
    image: str = "dados-abertos-agent",
) -> list[str]:
    script = Path(script_path).resolve()
    source = Path(data_path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--memory",
        "1g",
        "--cpus",
        "1",
        "--pids-limit",
        "128",
        "--entrypoint",
        "python",
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        f"AGENT_DATA_PATH=/data/{source.name}",
        "-e",
        f"AGENT_OUTPUT_JSON=/output/{output_filename}",
        "-v",
        f"{script}:/work/analysis_script.py:ro",
        "-v",
        f"{source.parent}:/data:ro",
        "-v",
        f"{out}:/output:rw",
        image,
        "/work/analysis_script.py",
    ]


def execute_script_in_sandbox(
    script_code: str,
    data_path: str | Path,
    output_dir: str | Path,
    *,
    output_filename: str,
    mode: str = "docker",
    image: str = "dados-abertos-agent",
    timeout_seconds: int = 60,
) -> SandboxExecutionResult:
    """Valida AST e executa script gerado em sandbox Docker (padrao) ou subprocesso restrito (testes)."""
    validate_generated_code_ast(script_code)

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = Path(data_path).resolve()

    with tempfile.TemporaryDirectory(prefix="dados_agent_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "analysis_script.py"
        script_path.write_text(script_code, encoding="utf-8")

        start = time.perf_counter()
        if mode == "docker":
            cmd = build_script_docker_command(
                script_path,
                source,
                out,
                output_filename=output_filename,
                image=image,
            )
            env = _minimal_docker_env()
        elif mode == "subprocess_restricted":
            cmd = [sys.executable, "-I", str(script_path)]
            env = {
                key: value
                for key, value in os.environ.items()
                if key in {"PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP"}
            }
            env["HOME"] = tmpdir
            env["MPLCONFIGDIR"] = str(Path(tmpdir) / "mpl")
            env["AGENT_DATA_PATH"] = str(source)
            env["AGENT_OUTPUT_JSON"] = str(out / output_filename)
        else:
            raise ValueError(f"Modo de sandbox invalido: {mode!r} (use 'docker' ou 'subprocess_restricted')")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=env,
                cwd=tmpdir,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return SandboxExecutionResult(
                exit_code=int(proc.returncode),
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_ms=round(elapsed_ms, 2),
                mode=mode,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return SandboxExecutionResult(
                exit_code=124,
                stdout=str(exc.stdout or ""),
                stderr=f"Execucao encerrada por timeout ({timeout_seconds}s).",
                duration_ms=round(elapsed_ms, 2),
                mode=mode,
                timed_out=True,
            )


def docker_reproduction(
    data_path: str | Path = "data/sample/dengue_municipal.csv",
    hypothesis: str = "dengue_saneamento",
    output_dir: str | Path = "artifacts",
    *,
    image: str = "dados-abertos-agent",
    seed: int = 42,
) -> tuple[int, str]:
    env = _minimal_docker_env()
    build = subprocess.run(
        ["docker", "build", "-t", image, "."],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    if build.returncode != 0:
        return build.returncode, build.stdout + build.stderr

    cmd = build_docker_command(
        data_path=data_path,
        hypothesis=hypothesis,
        output_dir=output_dir,
        image=image,
        seed=seed,
    )
    run = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    return run.returncode, run.stdout + run.stderr
