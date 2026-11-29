from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dados_abertos_agent.agent import AutonomousResearcher, InvestigationQueue
from dados_abertos_agent.analysis import run_investigation
from dados_abertos_agent.catalog import write_catalog
from dados_abertos_agent.connectors import (
    IBGESidraConnector,
    INMETConnector,
    LicenseValidationError,
    OpenDataSUSConnector,
    SampleRequiredError,
)
from dados_abertos_agent.llm import BudgetExceededError, BudgetTracker, build_provider
from dados_abertos_agent.memory import approve_hypothesis, negative_report, record_result
from dados_abertos_agent.notebook_runner import execute_notebook
from dados_abertos_agent.pilot import generate_pilot_dataset, run_pilot
from dados_abertos_agent.pipeline import build_municipal_panel
from dados_abertos_agent.preregistration import create_preregistration
from dados_abertos_agent.publisher import publish_site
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

    fetch = subparsers.add_parser(
        "fetch",
        help="Coleta dados de fontes publicas (amostra obrigatoria antes do download completo)",
    )
    fetch.add_argument("source", choices=["ibge", "datasus", "inmet"])
    fetch.add_argument(
        "--full",
        action="store_true",
        help="Executa download completo (exige recibo de amostra previa no diretorio de saida)",
    )
    fetch.add_argument("--limit", type=int, default=20, help="Limite de linhas na amostra")
    fetch.add_argument("--preset", default="populacao", help="Preset IBGE (populacao, pib_per_capita, saneamento)")
    fetch.add_argument("--table", default=None, help="Tabela SIDRA customizada (IBGE)")
    fetch.add_argument("--variable", default=None, help="Variavel SIDRA customizada (IBGE)")
    fetch.add_argument("--period", default=None, help="Periodo SIDRA (ex: 2022 ou last)")
    fetch.add_argument("--uf", default=None, help="Filtro de UF (ex: SP, RJ, SE)")
    fetch.add_argument("--year", type=int, default=2022, help="Ano de referencia (DATASUS)")
    fetch.add_argument("--geocodes", default=None, help="Lista de codigos IBGE separados por virgula (DATASUS)")
    fetch.add_argument("--input-file", default=None, help="Arquivo local SINAN/INMET para ingestao")
    fetch.add_argument("--cod-ibge", default=None, help="Codigo IBGE municipal (para CSV INMET)")
    fetch.add_argument("--output-dir", default="data/raw", help="Diretorio de saida")

    panel = subparsers.add_parser(
        "build-panel",
        help="Unifica dengue, IBGE e clima via DuckDB e exporta Parquet limpo",
    )
    panel.add_argument("--dengue", required=True, help="CSV/Parquet agregado de dengue municipal")
    panel.add_argument("--ibge", required=True, help="CSV/Parquet municipal do IBGE")
    panel.add_argument("--clima", default=None, help="CSV/Parquet opcional de clima (INMET)")
    panel.add_argument(
        "--output",
        default="data/derived/dengue_municipal_panel.parquet",
        help="Caminho do Parquet de saida",
    )
    panel.add_argument("--catalog-dir", default="artifacts", help="Diretorio para catalog.json")

    investigate = subparsers.add_parser("investigate", help="Executa uma investigacao")
    investigate.add_argument("path")
    investigate.add_argument("--hypothesis", required=True)
    investigate.add_argument("--output-dir", default="artifacts", help="Diretorio de saida")
    investigate.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    investigate.add_argument(
        "--replication-data",
        default=None,
        help="Segunda base (CSV/Parquet) para teste de replicacao (selo replicado)",
    )
    investigate.add_argument(
        "--period-col",
        default="ano",
        help="Coluna de periodo para replicacao temporal automatica em paineis multi-ano",
    )
    investigate.add_argument(
        "--domain",
        default="dengue",
        choices=["dengue", "csap_internacoes", "ideb_educacao", "trabalho_formal"],
        help="Dominio analitico (define desfecho, escala e regra de supressao)",
    )
    investigate.add_argument(
        "--overwrite-prereg",
        action="store_true",
        help="Permite sobrescrever um pre-registro existente com outra especificacao",
    )
    investigate.add_argument("--sandbox", action="store_true", help="Executa a reproducao em Docker")

    propose = subparsers.add_parser(
        "propose",
        help="Propoe hipoteses ineditas via LLM, pre-registra e enfileira para execucao",
    )
    propose.add_argument("path", help="CSV/Parquet a investigar")
    propose.add_argument("--count", type=int, default=3, help="Numero maximo de hipoteses a propor")
    propose.add_argument("--provider", default="heuristic", choices=["heuristic", "openai", "anthropic", "gemini"])
    propose.add_argument("--model", default=None, help="Modelo LLM primario")
    propose.add_argument("--replication-data", default=None, help="Segunda base opcional para replicacao")
    propose.add_argument("--seed", type=int, default=42, help="Semente aleatoria")
    propose.add_argument("--daily-budget", type=float, default=5.0, help="Orcamento diario USD")
    propose.add_argument("--per-job-budget", type=float, default=1.0, help="Orcamento por investigacao USD")
    propose.add_argument("--output-dir", default="artifacts", help="Diretorio de saida")

    run_queue = subparsers.add_parser(
        "run-queue",
        help="Executa ou retoma a fila persistente de investigacoes autonomas",
    )
    run_queue.add_argument("--output-dir", default="artifacts", help="Diretorio de saida")
    run_queue.add_argument("--provider", default="heuristic", choices=["heuristic", "openai", "anthropic", "gemini"])
    run_queue.add_argument("--model", default=None, help="Modelo LLM primario")
    run_queue.add_argument(
        "--adversarial-provider",
        default="heuristic",
        choices=["heuristic", "openai", "anthropic", "gemini"],
    )
    run_queue.add_argument("--adversarial-model", default=None, help="Segundo modelo (revisor adversario)")
    run_queue.add_argument("--max-jobs", type=int, default=None, help="Limite de jobs nesta rodada")
    run_queue.add_argument("--max-attempts", type=int, default=3, help="Limite de tentativas de depuracao")
    run_queue.add_argument("--daily-budget", type=float, default=5.0, help="Orcamento diario USD")
    run_queue.add_argument("--per-job-budget", type=float, default=1.0, help="Orcamento por investigacao USD")
    run_queue.add_argument(
        "--with-codegen",
        action="store_true",
        help="Gera e executa script Python via LLM no sandbox com loop de depuracao",
    )
    run_queue.add_argument(
        "--sandbox-mode",
        default="docker",
        choices=["docker", "subprocess_restricted"],
        help="Modo do sandbox para codigo gerado",
    )
    run_queue.add_argument("--resume-paused", action="store_true", help="Reenfileira jobs pausados por orcamento")

    status = subparsers.add_parser("status", help="Exibe metricas da fila, custo e taxa de aprovacao adversaria")
    status.add_argument("--output-dir", default="artifacts", help="Diretorio de artefatos")

    pilot = subparsers.add_parser(
        "pilot",
        help="Executa rodada piloto de N hipoteses (padrao 20) com verificacao de notebooks e metricas",
    )
    pilot.add_argument(
        "path",
        nargs="?",
        default="data/sample/dengue_pilot_panel.csv",
        help="CSV/Parquet para o piloto (gerado automaticamente se usar o caminho padrao)",
    )
    pilot.add_argument("--count", type=int, default=20, help="Numero de hipoteses na rodada piloto")
    pilot.add_argument("--provider", default="heuristic", choices=["heuristic", "openai", "anthropic", "gemini"])
    pilot.add_argument("--model", default=None, help="Modelo LLM primario")
    pilot.add_argument(
        "--adversarial-provider",
        default="heuristic",
        choices=["heuristic", "openai", "anthropic", "gemini"],
    )
    pilot.add_argument("--adversarial-model", default=None, help="Segundo modelo adversario")
    pilot.add_argument("--daily-budget", type=float, default=10.0, help="Orcamento diario USD")
    pilot.add_argument("--per-job-budget", type=float, default=1.0, help="Orcamento por investigacao USD")
    pilot.add_argument("--skip-notebooks", action="store_true", help="Nao reexecuta notebooks gerados")
    pilot.add_argument("--seed", type=int, default=42, help="Semente aleatoria")
    pilot.add_argument("--output-dir", default="artifacts/pilot", help="Diretorio de artefatos do piloto")

    verify_nb = subparsers.add_parser(
        "verify-notebook",
        help="Executa um notebook .ipynb em subprocesso isolado para validar reproducao",
    )
    verify_nb.add_argument("notebook_path", help="Caminho para o arquivo .ipynb")

    publish = subparsers.add_parser(
        "publish",
        help="Gera site estatico publicando EXCLUSIVAMENTE relatorios aprovados por humano + negativos",
    )
    publish.add_argument("--output-dir", default="artifacts", help="Diretorio de artefatos")
    publish.add_argument("--site-dir", default="site", help="Diretorio de saida do site estatico")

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

    review = subparsers.add_parser(
        "review",
        help="Revisao humana guiada dos relatorios pendentes de aprovacao",
    )
    review.add_argument("--output-dir", default="artifacts", help="Diretorio de artefatos")
    review.add_argument("--reviewer", default=None, help="Nome do revisor humano")
    review.add_argument(
        "--non-interactive",
        action="store_true",
        help="Apenas lista os relatorios pendentes sem abrir prompt interativo",
    )
    return parser


def _handle_fetch(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "ibge":
        connector = IBGESidraConnector()
        kwargs = {
            "preset": args.preset,
            "table": args.table,
            "variable": args.variable,
            "period": args.period,
            "uf": args.uf,
        }
    elif args.source == "datasus":
        connector = OpenDataSUSConnector()
        geocodes = [g.strip() for g in args.geocodes.split(",") if g.strip()] if args.geocodes else None
        kwargs = {
            "input_file": args.input_file,
            "geocodes": geocodes,
            "year": args.year,
        }
    else:
        connector = INMETConnector()
        kwargs = {
            "input_file": args.input_file,
            "cod_ibge": args.cod_ibge,
            "uf": args.uf,
        }

    try:
        if not args.full:
            preview = connector.fetch_sample(limit=args.limit, output_dir=out_dir, **kwargs)
            receipt_path = out_dir / f"{connector.metadata.source_id}_sample.json"
            print(f"Amostra salva em {receipt_path}")
            print(
                f"Fonte: {connector.metadata.name} | Licenca: {preview.license_name} | "
                f"Linhas amostra: {preview.sample_rows}"
            )
            return 0

        receipt_path = out_dir / f"{connector.metadata.source_id}_sample.json"
        frame = connector.fetch_full(require_sample=True, sample_receipt=receipt_path, **kwargs)
    except (LicenseValidationError, SampleRequiredError, ValueError, FileNotFoundError) as exc:
        print(f"Coleta bloqueada: {exc}", file=sys.stderr)
        return 2

    out_file = out_dir / f"{connector.metadata.source_id}.parquet"
    frame.to_parquet(out_file, index=False)
    print(f"Dados completos salvos em {out_file} ({len(frame)} linhas)")
    return 0


def _handle_review(args: argparse.Namespace) -> int:
    output_dir = args.output_dir
    memory_path = Path(output_dir) / "hypothesis_memory.json"
    if not memory_path.exists():
        print(f"Nenhum relatorio encontrado em {memory_path}")
        return 0
    records = json.loads(memory_path.read_text(encoding="utf-8"))
    rank = {"replicado": 0, "robusto": 1, "exploratorio": 2}
    pending = sorted(
        [r for r in records if not r.get("approved")],
        key=lambda r: (rank.get(r.get("evidence", "exploratorio"), 3), r.get("p_value_adjusted", 1.0)),
    )
    if not pending:
        print("Nenhum relatorio pendente de aprovacao humana.")
        return 0

    print(f"Relatorios pendentes de revisao humana: {len(pending)}")
    if args.non_interactive:
        for item in pending:
            print(
                f"- {item['hypothesis_id']} | selo={item['evidence']} | "
                f"confirmado={item['confirmed']} | p-BH={item['p_value_adjusted']:.4g} | "
                f"{item['question']}"
            )
        return 0

    reviewer = (args.reviewer or "").strip() or input("Nome do revisor humano: ").strip()
    if not reviewer:
        print("Revisao cancelada: nome do revisor obrigatorio.", file=sys.stderr)
        return 2

    approved_now = 0
    for item in pending:
        hid = item["hypothesis_id"]
        is_strong = item.get("evidence") in {"robusto", "replicado"} and bool(item.get("confirmed"))
        print(
            f"\n[{hid}] {item['question']}\n"
            f"  Selo: {item['evidence']} | Adversario confirmado: {item['confirmed']} | "
            f"p-BH: {item['p_value_adjusted']:.4g}"
        )
        choice = input("  Acao ([a]provar / [p]ular / [s]air): ").strip().lower()
        if choice == "s":
            break
        if choice != "a":
            continue
        notes = input("  Parecer/observacoes (opcional): ").strip()
        approve_hypothesis(
            output_dir,
            hid,
            reviewer,
            notes=notes,
            allow_exploratory=not is_strong,
        )
        approved_now += 1
        print(f"  -> '{hid}' aprovado por {reviewer}.")

    print(f"\nRevisao encerrada. Aprovados nesta sessao: {approved_now}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = getattr(args, "output_dir", "artifacts")

    if args.command == "catalog":
        catalog = write_catalog(args.path, output_dir, license_info=args.license)
        print(f"Catalogo escrito em {output_dir}/catalog.json")
        print(f"Linhas: {catalog['rows']}; colunas: {catalog['columns']}")
        return 0

    if args.command == "fetch":
        return _handle_fetch(args)

    if args.command == "build-panel":
        summary = build_municipal_panel(
            args.dengue,
            args.ibge,
            args.clima,
            output_path=args.output,
            catalog_dir=args.catalog_dir,
        )
        print(f"Painel Parquet gerado em {summary['output_path']}")
        print(
            f"Linhas: {summary['rows']} | Municipios: {summary['municipalities']} | "
            f"Anos: {summary['years']} | Taxa de match: {summary['join_match_rate']:.1%}"
        )
        return 0

    if args.command == "propose":
        primary_llm = build_provider(args.provider, model=args.model, role="primary")
        researcher = AutonomousResearcher(
            output_dir,
            primary_llm=primary_llm,
            daily_budget_usd=args.daily_budget,
            per_investigation_budget_usd=args.per_job_budget,
        )
        try:
            jobs = researcher.propose_and_enqueue(
                args.path,
                count=args.count,
                replication_data_path=args.replication_data,
                seed=args.seed,
            )
        except BudgetExceededError as exc:
            print(f"Orcamento excedido: {exc}", file=sys.stderr)
            return 2
        print(f"Hipoteses propostas e enfileiradas: {len(jobs)}")
        for job in jobs:
            print(f"- {job['hypothesis_id']} (status={job['status']})")
        return 0

    if args.command == "run-queue":
        primary_llm = build_provider(args.provider, model=args.model, role="primary")
        adv_llm = build_provider(
            args.adversarial_provider,
            model=args.adversarial_model,
            role="adversarial",
        )
        researcher = AutonomousResearcher(
            output_dir,
            primary_llm=primary_llm,
            adversarial_llm=adv_llm,
            daily_budget_usd=args.daily_budget,
            per_investigation_budget_usd=args.per_job_budget,
        )
        summary = researcher.process_queue(
            max_jobs=args.max_jobs,
            max_attempts=args.max_attempts,
            sandbox_mode=args.sandbox_mode,
            with_codegen=args.with_codegen,
            resume_paused=args.resume_paused,
        )
        stats = summary["queue_stats"]
        budget = summary["budget_summary"]
        print(
            f"Processados nesta rodada: {len(summary['processed'])} | "
            f"Taxa aprovacao adversaria: {stats['adversarial_approval_rate']:.1%} | "
            f"Custo total: ${budget['total_cost_usd']:.4f}"
        )
        if summary["budget_paused"]:
            print("Fila pausada por teto de orcamento. Use --resume-paused quando liberar orcamento.")
        return 0

    if args.command == "status":
        queue_stats = InvestigationQueue(output_dir).stats()
        budget_stats = BudgetTracker(output_dir).summary()
        print(json.dumps({"queue": queue_stats, "budget": budget_stats}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "pilot":
        data_file = Path(args.path)
        if not data_file.exists() and str(args.path).endswith("dengue_pilot_panel.csv"):
            generate_pilot_dataset(data_file)
        primary_llm = build_provider(args.provider, model=args.model, role="primary")
        adv_llm = build_provider(
            args.adversarial_provider,
            model=args.adversarial_model,
            role="adversarial",
        )
        summary = run_pilot(
            data_file,
            output_dir,
            count=args.count,
            primary_llm=primary_llm,
            adversarial_llm=adv_llm,
            daily_budget_usd=args.daily_budget,
            per_investigation_budget_usd=args.per_job_budget,
            execute_notebooks=not args.skip_notebooks,
            seed=args.seed,
        )
        repro = (
            f"{summary['notebook_reproduction_rate']:.1%}"
            if summary["notebook_reproduction_rate"] is not None
            else "n/a"
        )
        print(
            f"Piloto concluido: {summary['hypotheses_tested']} hipoteses | "
            f"replicado={summary['evidence_breakdown']['replicado']} | "
            f"robusto={summary['evidence_breakdown']['robusto']} | "
            f"negativas={summary['negative_hypotheses_count']} | "
            f"aprovacao adversaria={summary['adversarial_approval_rate']:.1%} | "
            f"reproducao notebooks={repro}"
        )
        print(f"Resumo salvo em {output_dir}/pilot-summary.md")
        return 0

    if args.command == "verify-notebook":
        res = execute_notebook(args.notebook_path)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["reproduced"] else 1

    if args.command == "publish":
        res = publish_site(output_dir, args.site_dir)
        print(f"Site estatico gerado em {res['index_path']}")
        print(
            f"Publicados (aprovacao humana verificada): {len(res['published_ids'])} | "
            f"Ignorados sem aprovacao: {len(res['skipped_unapproved'])} | "
            f"Bloqueados por divergencia de hash: {len(res['blocked_tampered'])}"
        )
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
            replication_data_path=args.replication_data,
            period_col=args.period_col,
            domain=args.domain,
        )
        memory_entry = record_result(output_dir, result, preregistration)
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
        if result.get("replication"):
            print(
                f"Replicacao ({result['replication']['mode']}): "
                f"{result['replication']['replicated']}"
            )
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

    if args.command == "review":
        return _handle_review(args)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
