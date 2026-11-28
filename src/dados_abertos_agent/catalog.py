from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from dados_abertos_agent.preregistration import sha256


def load_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Arquivo de dados nao encontrado: {source}")

    suffix = source.suffix.lower()
    con = duckdb.connect(":memory:")
    try:
        if suffix == ".parquet":
            return con.execute("SELECT * FROM read_parquet(?)", [str(source)]).df()
        if suffix == ".csv":
            return con.execute("SELECT * FROM read_csv_auto(?, header=true)", [str(source)]).df()
        raise ValueError(f"Formato de arquivo nao suportado: {suffix}")
    finally:
        con.close()


def profile_csv(
    path: str | Path,
    *,
    license_info: str = "A confirmar pela fonte original",
    attribution: str | None = None,
    sample_only: bool = True,
) -> dict:
    source = Path(path)
    frame = load_table(source)

    numeric_summary: dict[str, dict[str, float | None]] = {}
    for col in frame.select_dtypes(include=["number"]).columns:
        series = frame[col].dropna()
        if series.empty:
            numeric_summary[col] = {"min": None, "max": None, "mean": None}
        else:
            numeric_summary[col] = {
                "min": float(series.min()),
                "max": float(series.max()),
                "mean": float(series.mean()),
            }

    metadata = {
        "source": str(source),
        "data_sha256": sha256(source),
        "profiled_at": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "types": {name: str(dtype) for name, dtype in frame.dtypes.items()},
        "nulls": {name: int(count) for name, count in frame.isna().sum().items()},
        "cardinality": {name: int(frame[name].nunique(dropna=True)) for name in frame.columns},
        "numeric_summary": numeric_summary,
        "license": license_info,
        "attribution": attribution or "Nao informada (confirmar antes da publicacao)",
        "period": None,
        "sample_only": bool(sample_only),
    }
    if "ano" in frame and not frame["ano"].dropna().empty:
        metadata["period"] = {
            "start": int(frame["ano"].min()),
            "end": int(frame["ano"].max()),
        }
    return metadata


def write_catalog(
    path: str | Path,
    output_dir: str | Path,
    *,
    license_info: str = "A confirmar pela fonte original",
    attribution: str | None = None,
    sample_only: bool = True,
) -> dict:
    catalog = profile_csv(
        path,
        license_info=license_info,
        attribution=attribution,
        sample_only=sample_only,
    )
    catalog_dir = Path(output_dir)
    catalog_dir.mkdir(parents=True, exist_ok=True)
    output = catalog_dir / "catalog.json"
    output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    return catalog
