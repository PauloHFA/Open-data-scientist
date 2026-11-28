from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dados_abertos_agent.analysis import run_investigation
from dados_abertos_agent.catalog import write_catalog
from dados_abertos_agent.memory import approve_hypothesis, negative_report, record_result
from dados_abertos_agent.preregistration import create_preregistration
from dados_abertos_agent.reporting import generate_reports
from dados_abertos_agent.sandbox import docker_reproduction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dados-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog = subparsers.add_parser("catalog", help="Perfil de um arquivo CSV ou Parquet")
    catalog.add_argument("path")
    catalog.add_argument("--output-dir", default="artifacts", help="Diretorio de saida")
    catalog.add_argument(
        "--license",
        default="A confirmar pela fonte original",
        help="Licenca dos dados informada pela fonte",
    )

    investigate = subparsers.add_parser("investigate", help="Executa uma investigacao")
    investigate.add_argument("path")
    investigate.add_argument("--hypothesis", required=True)
    investigate.add_argument("--output-dir", default="artifacts", help="Diretorio de saida")
    investigate.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    investigate.add_argument(
        "--overwrite-prereg",
        action="store_true",
        help="Permite sobrescrever um pre-registro existente com outra especificacao",
    )
    investigate.add_argument("--sandbox", action="store_true", help="Executa a reproducao em Docker")

    negatives = subparsers.add_parser("negatives", help="Gera o relatorio de hipoteses negativas")
    negatives.add_argument("--output-dir", default="artifacts", help="Diretorio de saida")

    approve = subparsers.add_parser("approve", help="Registra aprovacao humana auditavel")
    approve.add_argument("hypothesis_id", help="ID da hipotese a aprovar")
    approve.add_argument("--reviewer", required=True, help="Nome do revisor humano")
    approve.add_argument("--notes", default="", help="Observacoes ou parecer da revisao")
    approve.add_argument(
        "--allow-exploratory",
        action="store_true",
        help="Permite aprovar explicitamente uma hipotese com selo exploratorio",
    )
    approve.add_argument("--output-dir", default="artifacts", help="Diretorio de artefatos")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = getattr(args, "output_dir", "artifacts")

    if args.command == "catalog":
        catalog = write_catalog(args.path, output_dir, license_info=args.license)
        print(f"Catalogo escrito em {output_dir}/catalog.json")
        print(f"Linhas: {catalog['rows']}; colunas: {catalog['columns']}")
        return 0

    if args.command == "investigate":
        if args.sandbox:
            code, output = docker_reproduction(
                data_path=args.path,
                hypothesis=args.hypothesis,
                output_dir=output_dir,
                seed=args.seed,
            )
            print(output)
            return code

        catalog = write_catalog(args.path, output_dir)
        preregistration = create_preregistration(
            args.hypothesis,
            args.path,
            output_dir,
            seed=args.seed,
            overwrite=args.overwrite_prereg,
        )
        result = run_investigation(
            args.path,
            args.hypothesis,
            output_dir,
            preregistration=preregistration,
            seed=args.seed,
        )
        memory_entry = record_result(output_dir, result, preregistration)
        # Keep result and result JSON synced with family BH update
        result["p_value_adjusted"] = memory_entry["p_value_adjusted"]
        result["multiple_testing_family_size"] = memory_entry["multiple_testing_family_size"]
        result["evidence"] = memory_entry["evidence"]
        (Path(output_dir) / f"{args.hypothesis}-result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        markdown, notebook = generate_reports(
            args.path,
            result,
            preregistration,
            catalog,
            output_dir,
        )
        print(f"Selo de evidencia: {result['evidence']}")
        print(f"Revisor adversario confirmado: {result['adversarial']['confirmed']}")
        print(
            f"p-valor bruto: {result['p_value_raw']:.4g} | "
            f"p-valor BH (m={result['multiple_testing_family_size']}): {result['p_value_adjusted']:.4g}"
        )
        print(f"Relatorio: {markdown}")
        print(f"Notebook: {notebook}")
        return 0

    if args.command == "negatives":
        path = negative_report(output_dir)
        print(f"Relatorio de negativos: {path}")
        return 0

    if args.command == "approve":
        try:
            record = approve_hypothesis(
                output_dir,
                args.hypothesis_id,
                args.reviewer,
                notes=args.notes,
                allow_exploratory=args.allow_exploratory,
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            print(f"Aprovacao negada: {exc}", file=sys.stderr)
            return 2
        print(
            f"Hipotese '{record['hypothesis_id']}' aprovada por {record['reviewer']} "
            f"em {record['approved_at']} (report_sha256={record['report_sha256'][:12]}...)"
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
