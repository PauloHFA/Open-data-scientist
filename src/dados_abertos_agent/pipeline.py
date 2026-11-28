from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from dados_abertos_agent.catalog import load_table, profile_csv
from dados_abertos_agent.connectors.base import normalize_ibge_code
from dados_abertos_agent.preregistration import sha256

VARIABLE_DICTIONARY: dict[str, str] = {
    "cod_ibge_6": "Codigo municipal IBGE de 6 digitos (chave DATASUS/SINAN)",
    "cod_ibge_7": "Codigo municipal IBGE de 7 digitos com digito verificador",
    "municipio": "Nome do municipio",
    "uf": "Sigla da Unidade da Federacao",
    "ano": "Ano de referencia da observacao",
    "dengue_casos": "Contagem anual agregada de casos notificados de dengue",
    "populacao": "Populacao residente municipal (IBGE)",
    "renda": "Indicador socioeconomico/renda municipal (IBGE)",
    "saneamento": "Percentual de cobertura de saneamento/esgoto municipal",
    "temperatura": "Temperatura media anual do ar em graus Celsius (INMET)",
    "precipitacao": "Precipitacao anual acumulada em milimetros (INMET)",
}


def _ensure_ibge_columns(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    cols_lower = {c.lower(): c for c in work.columns}
    if "cod_ibge_6" in cols_lower and "cod_ibge_7" in cols_lower:
        work["cod_ibge_6"] = work[cols_lower["cod_ibge_6"]].astype(str).str.strip()
        work["cod_ibge_7"] = work[cols_lower["cod_ibge_7"]].astype(str).str.strip()
        return work

    code_col = next(
        (
            cols_lower[k]
            for k in ("cod_ibge", "cod_ibge_7", "cod_ibge_6", "id_municip", "co_municip", "geocode")
            if k in cols_lower
        ),
        None,
    )
    if code_col is None:
        return work

    pairs = work[code_col].apply(lambda v: normalize_ibge_code(v) if pd.notna(v) else (None, None))
    work["cod_ibge_6"] = [p[0] for p in pairs]
    work["cod_ibge_7"] = [p[1] for p in pairs]
    return work


def build_municipal_panel(
    dengue_path: str | Path,
    ibge_path: str | Path,
    clima_path: str | Path | None = None,
    *,
    output_path: str | Path = "data/derived/dengue_municipal_panel.parquet",
    catalog_dir: str | Path | None = None,
    sources_metadata: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unifica bases municipais (dengue, IBGE e clima opcional) via DuckDB e exporta Parquet limpo."""
    dengue_df = _ensure_ibge_columns(load_table(dengue_path))
    ibge_df = _ensure_ibge_columns(load_table(ibge_path))

    if "cod_ibge_6" not in dengue_df.columns or "cod_ibge_6" not in ibge_df.columns:
        raise ValueError("As bases de dengue e IBGE precisam conter codigo municipal IBGE (6 ou 7 digitos).")

    if "ano" not in dengue_df.columns:
        raise ValueError("A base de dengue precisa conter a coluna 'ano'.")

    # Determine if IBGE covariates are multi-year or static (e.g. Censo 2022 applied to multiple years)
    ibge_has_multi_year = "ano" in ibge_df.columns and ibge_df["ano"].dropna().nunique() > 1

    con = duckdb.connect(":memory:")
    try:
        con.register("dengue_tbl", dengue_df)
        con.register("ibge_tbl", ibge_df)

        ibge_value_cols = [
            c
            for c in ibge_df.columns
            if c not in {"cod_ibge_6", "cod_ibge_7", "municipio", "uf", "ano", "cod_ibge"}
        ]
        ibge_select = ", ".join(f'i."{col}"' for col in ibge_value_cols)
        ibge_select_sql = f", {ibge_select}" if ibge_select else ""

        ibge_join_cond = (
            "d.cod_ibge_6 = i.cod_ibge_6 AND d.ano = i.ano"
            if ibge_has_multi_year
            else "d.cod_ibge_6 = i.cod_ibge_6"
        )

        # Deduplicate IBGE per join key to prevent row fan-out
        ibge_key = "cod_ibge_6, ano" if ibge_has_multi_year else "cod_ibge_6"
        con.execute(
            f"""
            CREATE TEMP VIEW ibge_dedup AS
            SELECT * FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY {ibge_key}) AS _rn
                FROM ibge_tbl
                WHERE cod_ibge_6 IS NOT NULL
            ) WHERE _rn = 1
            """
        )

        municipio_expr = (
            "COALESCE(i.municipio, d.municipio)"
            if "municipio" in ibge_df.columns and "municipio" in dengue_df.columns
            else "i.municipio"
            if "municipio" in ibge_df.columns
            else "d.municipio"
            if "municipio" in dengue_df.columns
            else "d.cod_ibge_7"
        )
        uf_expr = (
            "COALESCE(i.uf, d.uf)"
            if "uf" in ibge_df.columns and "uf" in dengue_df.columns
            else "i.uf"
            if "uf" in ibge_df.columns
            else "d.uf"
            if "uf" in dengue_df.columns
            else "NULL"
        )

        base_sql = f"""
        SELECT
            d.cod_ibge_6,
            COALESCE(d.cod_ibge_7, i.cod_ibge_7) AS cod_ibge_7,
            {municipio_expr} AS municipio,
            {uf_expr} AS uf,
            CAST(d.ano AS INTEGER) AS ano,
            CAST(d.dengue_casos AS DOUBLE) AS dengue_casos
            {ibge_select_sql}
        FROM dengue_tbl d
        INNER JOIN ibge_dedup i
            ON {ibge_join_cond}
        WHERE d.cod_ibge_6 IS NOT NULL
        """

        if clima_path is not None:
            clima_df = _ensure_ibge_columns(load_table(clima_path))
            con.register("clima_tbl", clima_df)
            clima_value_cols = [
                c
                for c in clima_df.columns
                if c not in {"cod_ibge_6", "cod_ibge_7", "municipio", "uf", "ano", "cod_ibge"}
                and c not in ibge_value_cols
            ]
            clima_select = ", ".join(f'c."{col}"' for col in clima_value_cols)
            clima_select_sql = f", {clima_select}" if clima_select else ""

            if "cod_ibge_6" in clima_df.columns and clima_df["cod_ibge_6"].notna().any():
                con.execute(
                    """
                    CREATE TEMP VIEW clima_dedup AS
                    SELECT * FROM (
                        SELECT *, ROW_NUMBER() OVER (PARTITION BY cod_ibge_6, ano) AS _rn
                        FROM clima_tbl
                        WHERE cod_ibge_6 IS NOT NULL
                    ) WHERE _rn = 1
                    """
                )
                clima_join = "b.cod_ibge_6 = c.cod_ibge_6 AND b.ano = CAST(c.ano AS INTEGER)"
            else:
                con.execute(
                    """
                    CREATE TEMP VIEW clima_dedup AS
                    SELECT * FROM (
                        SELECT *, ROW_NUMBER() OVER (PARTITION BY UPPER(municipio), UPPER(uf), ano) AS _rn
                        FROM clima_tbl
                    ) WHERE _rn = 1
                    """
                )
                clima_join = (
                    "UPPER(b.municipio) = UPPER(c.municipio) "
                    "AND UPPER(b.uf) = UPPER(c.uf) "
                    "AND b.ano = CAST(c.ano AS INTEGER)"
                )

            final_sql = f"""
            WITH base AS ({base_sql})
            SELECT b.*{clima_select_sql}
            FROM base b
            LEFT JOIN clima_dedup c
                ON {clima_join}
            ORDER BY b.ano, b.cod_ibge_6
            """
        else:
            final_sql = f"{base_sql} ORDER BY d.ano, d.cod_ibge_6"

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        panel_df = con.execute(final_sql).df()
        con.execute(f"COPY ({final_sql}) TO ? (FORMAT PARQUET)", [str(out)])
    finally:
        con.close()

    dengue_rows = int(len(dengue_df))
    panel_rows = int(len(panel_df))
    match_rate = float(panel_rows / dengue_rows) if dengue_rows > 0 else 0.0

    default_sources = sources_metadata or [
        {"role": "dengue", "path": str(dengue_path), "sha256": sha256(dengue_path)},
        {"role": "ibge", "path": str(ibge_path), "sha256": sha256(ibge_path)},
        *(
            [{"role": "clima", "path": str(clima_path), "sha256": sha256(clima_path)}]
            if clima_path is not None
            else []
        ),
    ]

    summary = {
        "output_path": str(out),
        "output_sha256": sha256(out),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "rows": panel_rows,
        "columns": list(panel_df.columns),
        "municipalities": int(panel_df["cod_ibge_6"].nunique()) if panel_rows else 0,
        "years": sorted(int(y) for y in panel_df["ano"].dropna().unique()) if panel_rows else [],
        "ufs": sorted(str(u) for u in panel_df["uf"].dropna().unique()) if "uf" in panel_df and panel_rows else [],
        "join_match_rate": round(match_rate, 4),
        "sources": default_sources,
        "dictionary": {col: VARIABLE_DICTIONARY.get(col, "Variavel derivada") for col in panel_df.columns},
    }

    if catalog_dir is not None:
        cat_dir = Path(catalog_dir)
        cat_dir.mkdir(parents=True, exist_ok=True)
        catalog = profile_csv(
            out,
            license_info="CC-BY-4.0 (Derivado de dados abertos publicos - verificar fontes)",
            attribution="OpenDATASUS / IBGE SIDRA / INMET",
            sample_only=False,
        )
        catalog["dictionary"] = summary["dictionary"]
        catalog["coverage"] = {
            "municipalities": summary["municipalities"],
            "years": summary["years"],
            "ufs": summary["ufs"],
            "join_match_rate": summary["join_match_rate"],
        }
        catalog["sources"] = default_sources
        (cat_dir / "catalog.json").write_text(
            json.dumps(catalog, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return summary
