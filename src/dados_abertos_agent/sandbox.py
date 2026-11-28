from __future__ import annotations

import os
import subprocess
from pathlib import Path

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


def _minimal_docker_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key in _SAFE_DOCKER_ENV_KEYS}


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
