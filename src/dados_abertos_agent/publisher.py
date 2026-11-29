from __future__ import annotations

import html
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment

from dados_abertos_agent.agent.queue import InvestigationQueue
from dados_abertos_agent.llm.budget import BudgetTracker
from dados_abertos_agent.memory import negative_report
from dados_abertos_agent.preregistration import sha256

_JINJA_ENV = Environment(autoescape=True)


def _format_inline_md(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def markdown_to_html(md_text: str) -> str:
    """Converte Markdown dos relatorios em HTML semantico seguro (escape XSS previo)."""
    lines = md_text.splitlines()
    out: list[str] = []
    in_list = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue

        if line.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{_format_inline_md(line[4:])}</h3>")
        elif line.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h2>{_format_inline_md(line[3:])}</h2>")
        elif line.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h1>{_format_inline_md(line[2:])}</h1>")
        elif line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_format_inline_md(line[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{_format_inline_md(line)}</p>")

    if in_list:
        out.append("</ul>")
    return "\n".join(out)


_BASE_CSS = """
:root {
  --bg: #0b1020;
  --surface: #121933;
  --surface-alt: #182244;
  --text: #e6ecff;
  --muted: #98a6cc;
  --accent: #4cc9f0;
  --green: #38d9a9;
  --amber: #ffd166;
  --red: #ff6b6b;
  --border: #25335e;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.65;
}
header {
  border-bottom: 1px solid var(--border);
  background: var(--surface);
  padding: 1.5rem 2rem;
}
header h1 { margin: 0 0 0.3rem; font-size: 1.6rem; }
header p { margin: 0; color: var(--muted); }
nav { margin-top: 0.8rem; display: flex; gap: 1rem; flex-wrap: wrap; }
nav a { color: var(--accent); text-decoration: none; font-weight: 600; }
nav a:hover { text-decoration: underline; }
main { max-width: 1080px; margin: 2rem auto; padding: 0 1.5rem 3rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
.charts-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; margin: 1.2rem 0; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.1rem 1.2rem;
}
.kpi-label { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 1.6rem; font-weight: 700; margin-top: 0.25rem; }
.badge {
  display: inline-block;
  padding: 0.18rem 0.6rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
}
.badge-replicado { background: rgba(56, 217, 169, 0.18); color: var(--green); border: 1px solid var(--green); }
.badge-robusto { background: rgba(76, 201, 240, 0.18); color: var(--accent); border: 1px solid var(--accent); }
.badge-exploratorio { background: rgba(255, 209, 102, 0.18); color: var(--amber); border: 1px solid var(--amber); }
.callout {
  background: rgba(255, 209, 102, 0.08);
  border-left: 4px solid var(--amber);
  padding: 1rem 1.2rem;
  border-radius: 6px;
  margin: 1.5rem 0;
  color: var(--text);
}
article.report-body {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.5rem 1.8rem;
}
article.report-body h1 { font-size: 1.4rem; margin-top: 0; }
article.report-body h2 { font-size: 1.15rem; margin-top: 1.6rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; color: var(--accent); }
article.report-body ul { padding-left: 1.3rem; }
article.report-body li { margin-bottom: 0.35rem; }
table { width: 100%; border-collapse: collapse; margin-top: 1rem; background: var(--surface); border-radius: 8px; overflow: hidden; }
th, td { text-align: left; padding: 0.75rem 0.9rem; border-bottom: 1px solid var(--border); font-size: 0.92rem; }
th { background: var(--surface-alt); color: var(--muted); font-weight: 600; }
code, pre { background: var(--surface-alt); border-radius: 6px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
code { padding: 0.12rem 0.38rem; font-size: 0.88em; }
pre { padding: 1rem; overflow-x: auto; border: 1px solid var(--border); white-space: pre-wrap; }
img.chart { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; }
a { color: var(--accent); }
footer { border-top: 1px solid var(--border); color: var(--muted); text-align: center; padding: 1.5rem; font-size: 0.85rem; }
"""

_INDEX_TEMPLATE = _JINJA_ENV.from_string(
    """<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Open Data Scientist — Relatorios Auditaveis</title>
  <style>{{ css | safe }}</style>
</head>
<body>
  <header>
    <h1>Open Data Scientist</h1>
    <p>Investigacoes auditaveis em dados publicos brasileiros com pre-registro imutavel, revisao adversaria e aprovacao humana.</p>
    <nav>
      <a href="index.html">Painel &amp; Relatorios Aprovados</a>
      <a href="negatives.html">Relatorio de Negativos ({{ metrics.negative_hypotheses_count }})</a>
      <a href="metrics.json">Metricas JSON</a>
    </nav>
  </header>
  <main>
    <section class="grid">
      <div class="card">
        <div class="kpi-label">Hipoteses Testadas</div>
        <div class="kpi-value">{{ metrics.hypotheses_tested }}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Aprovacao Adversaria</div>
        <div class="kpi-value">{{ "%.1f"|format(metrics.adversarial_approval_rate * 100) }}%</div>
      </div>
      <div class="card">
        <div class="kpi-label">Taxa de Reproducao</div>
        <div class="kpi-value">{% if metrics.notebook_reproduction_rate is not none %}{{ "%.1f"|format(metrics.notebook_reproduction_rate * 100) }}%{% else %}N/D{% endif %}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Custo Medio / Relatorio</div>
        <div class="kpi-value">${{ "%.4f"|format(metrics.avg_cost_per_report_usd) }}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Hipoteses Refutadas</div>
        <div class="kpi-value">{{ metrics.negative_hypotheses_count }}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Publicados (Aprovacao Humana)</div>
        <div class="kpi-value">{{ metrics.published_reports_count }}</div>
      </div>
    </section>

    <div class="callout">
      <strong>Aviso metodologico obrigatorio:</strong> Correlacao ecologica em dados municipais nao demonstra causalidade,
      nao permite inferencia sobre individuos (falacia ecologica) e nao constitui conclusao clinica ou recomendacao de saude publica.
      Contagens menores que 10 casos sao suprimidas para protecao contra reidentificacao.
    </div>

    <h2>Relatorios Aprovados para Publicacao</h2>
    {% if published %}
    <table>
      <thead>
        <tr>
          <th>Hipotese</th>
          <th>Pergunta</th>
          <th>Selo</th>
          <th>p-BH</th>
          <th>Aprovado por</th>
          <th>Artefatos</th>
        </tr>
      </thead>
      <tbody>
        {% for item in published %}
        <tr>
          <td><a href="reports/{{ item.hypothesis_id }}.html"><code>{{ item.hypothesis_id }}</code></a></td>
          <td>{{ item.question }}</td>
          <td><span class="badge badge-{{ item.evidence }}">{{ item.evidence }}</span></td>
          <td>{{ "%.4g"|format(item.p_value_adjusted) }}</td>
          <td>{{ item.reviewer }}</td>
          <td>
            <a href="reports/{{ item.hypothesis_id }}.html">Relatorio</a> |
            <a href="assets/{{ item.hypothesis_id }}.ipynb">Notebook</a>
          </td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p>Nenhum relatorio foi publicado ainda. Todo relatorio exige aprovacao humana explicita via <code>dados-agent approve &lt;hypothesis_id&gt; --reviewer "&lt;nome&gt;"</code> antes da publicacao.</p>
    {% endif %}

    <h2>Reproducao Independente</h2>
    <pre>make reproduce
# ou via Docker sem rede e somente leitura:
dados-agent investigate data/sample/dengue_municipal_multiyear.csv --hypothesis dengue_saneamento --sandbox</pre>
  </main>
  <footer>
    Gerado em {{ metrics.published_at }} UTC · Open Data Scientist
  </footer>
</body>
</html>
"""
)

_REPORT_TEMPLATE = _JINJA_ENV.from_string(
    """<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ item.hypothesis_id }} — Open Data Scientist</title>
  <style>{{ css | safe }}</style>
</head>
<body>
  <header>
    <h1>{{ item.question }}</h1>
    <p>
      <span class="badge badge-{{ item.evidence }}">{{ item.evidence }}</span>
      &nbsp;· Aprovado por <strong>{{ item.reviewer }}</strong> em {{ item.approved_at }}
    </p>
    <nav>
      <a href="../index.html">&larr; Voltar ao painel</a>
      <a href="../assets/{{ item.hypothesis_id }}.ipynb">Baixar Notebook (.ipynb)</a>
      <a href="../assets/{{ item.hypothesis_id }}.md">Baixar Markdown (.md)</a>
      <a href="../negatives.html">Relatorio de Negativos</a>
    </nav>
  </header>
  <main>
    <div class="callout">
      <strong>Auditoria de integridade:</strong> SHA-256 do relatorio <code>{{ item.report_sha256[:16] }}...</code> ·
      SHA-256 do notebook <code>{{ item.notebook_sha256[:16] }}...</code>
      {% if item.notes %}<br><strong>Parecer humano:</strong> {{ item.notes }}{% endif %}
    </div>

    {% if item.has_chart or item.has_forest %}
    <h2>Visualizacoes e Diagnosticos</h2>
    <div class="charts-grid">
      {% if item.has_chart %}
      <div class="card">
        <div class="kpi-label">Associacao Ecologica</div>
        <img class="chart" src="../assets/{{ item.hypothesis_id }}.png" alt="Grafico da hipotese {{ item.hypothesis_id }}">
      </div>
      {% endif %}
      {% if item.has_forest %}
      <div class="card">
        <div class="kpi-label">Forest Plot de Robustez</div>
        <img class="chart" src="../assets/{{ item.hypothesis_id }}_forest.png" alt="Forest plot da hipotese {{ item.hypothesis_id }}">
      </div>
      {% endif %}
    </div>
    {% endif %}

    <article class="report-body">
      {{ item.report_html | safe }}
    </article>
  </main>
  <footer>
    Open Data Scientist · Publicacao mediante aprovacao humana auditada
  </footer>
</body>
</html>
"""
)

_NEGATIVES_TEMPLATE = _JINJA_ENV.from_string(
    """<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Relatorio de Negativos — Open Data Scientist</title>
  <style>{{ css | safe }}</style>
</head>
<body>
  <header>
    <h1>Relatorio de Negativos</h1>
    <p>Todas as hipoteses testadas que nao sobreviveram a correcao Benjamini-Hochberg ou ao revisor adversario permanecem publicas para transparencia cientifica.</p>
    <nav>
      <a href="index.html">&larr; Voltar ao painel</a>
      <a href="metrics.json">Metricas JSON</a>
    </nav>
  </header>
  <main>
    <p><strong>Total de hipoteses registradas:</strong> {{ total_count }} · <strong>Negativas / nao confirmadas:</strong> {{ negatives | length }}</p>
    {% if negatives %}
    <table>
      <thead>
        <tr>
          <th>ID</th>
          <th>Pergunta</th>
          <th>Selo</th>
          <th>Adversario</th>
          <th>p-bruto</th>
          <th>p-BH</th>
          <th>Familia (m)</th>
        </tr>
      </thead>
      <tbody>
        {% for item in negatives %}
        <tr>
          <td><code>{{ item.hypothesis_id }}</code></td>
          <td>{{ item.question }}</td>
          <td><span class="badge badge-{{ item.evidence }}">{{ item.evidence }}</span></td>
          <td>{{ "confirmado" if item.confirmed else "nao confirmado" }}</td>
          <td>{% if item.p_value_raw is not none %}{{ "%.4g"|format(item.p_value_raw) }}{% else %}N/D{% endif %}</td>
          <td>{{ "%.4g"|format(item.p_value_adjusted) }}</td>
          <td>{{ item.multiple_testing_family_size or "-" }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p>Nenhuma hipotese negativa registrada.</p>
    {% endif %}
  </main>
  <footer>
    Open Data Scientist · Registro transparente de resultados nulos e refutados
  </footer>
</body>
</html>
"""
)


def publish_site(
    output_dir: str | Path = "artifacts",
    site_dir: str | Path = "site",
    *,
    include_negatives: bool = True,
) -> dict[str, Any]:
    """Gera site estatico publicando EXCLUSIVAMENTE relatorios com aprovacao humana e hashes integros."""
    artifacts = Path(output_dir)
    site = Path(site_dir)
    reports_dir = site / "reports"
    assets_dir = site / "assets"
    reports_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    memory_path = artifacts / "hypothesis_memory.json"
    memory: list[dict[str, Any]] = (
        json.loads(memory_path.read_text(encoding="utf-8")) if memory_path.exists() else []
    )
    approvals_path = artifacts / "approvals.json"
    approvals_list: list[dict[str, Any]] = (
        json.loads(approvals_path.read_text(encoding="utf-8")) if approvals_path.exists() else []
    )

    latest_approvals: dict[str, dict[str, Any]] = {}
    for app in approvals_list:
        hid = app.get("hypothesis_id")
        if hid:
            latest_approvals[str(hid)] = app

    published_items: list[dict[str, Any]] = []
    skipped_unapproved: list[str] = []
    blocked_tampered: list[dict[str, str]] = []

    for entry in memory:
        hid = str(entry["hypothesis_id"])
        approval = latest_approvals.get(hid)
        if not entry.get("approved") or approval is None:
            entry["published"] = False
            skipped_unapproved.append(hid)
            continue

        md_src = artifacts / f"{hid}.md"
        nb_src = artifacts / f"{hid}.ipynb"
        png_src = artifacts / f"{hid}.png"
        forest_src = artifacts / f"{hid}_forest.png"

        if not md_src.exists() or not nb_src.exists():
            entry["published"] = False
            blocked_tampered.append({"hypothesis_id": hid, "reason": "Artefato aprovado ausente"})
            continue

        current_md_sha = sha256(md_src)
        current_nb_sha = sha256(nb_src)
        if (
            current_md_sha != approval.get("report_sha256")
            or current_nb_sha != approval.get("notebook_sha256")
        ):
            entry["published"] = False
            blocked_tampered.append(
                {
                    "hypothesis_id": hid,
                    "reason": "Hash SHA-256 divergiu apos a aprovacao humana (possivel adulteracao)",
                }
            )
            continue

        shutil.copy2(md_src, assets_dir / f"{hid}.md")
        shutil.copy2(nb_src, assets_dir / f"{hid}.ipynb")
        has_chart = png_src.exists()
        if has_chart:
            shutil.copy2(png_src, assets_dir / f"{hid}.png")
        has_forest = forest_src.exists()
        if has_forest:
            shutil.copy2(forest_src, assets_dir / f"{hid}_forest.png")

        md_text = md_src.read_text(encoding="utf-8")
        item_ctx = {
            "hypothesis_id": hid,
            "question": entry["question"],
            "evidence": entry["evidence"],
            "p_value_adjusted": float(entry["p_value_adjusted"]),
            "reviewer": approval["reviewer"],
            "approved_at": approval["approved_at"],
            "notes": approval.get("notes", ""),
            "report_sha256": current_md_sha,
            "notebook_sha256": current_nb_sha,
            "has_chart": has_chart,
            "has_forest": has_forest,
            "report_html": markdown_to_html(md_text),
        }
        (reports_dir / f"{hid}.html").write_text(
            _REPORT_TEMPLATE.render(item=item_ctx, css=_BASE_CSS),
            encoding="utf-8",
        )
        entry["published"] = True
        published_items.append(item_ctx)

    if memory_path.exists():
        memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")

    negatives = [
        item
        for item in memory
        if not item.get("confirmed") or item.get("evidence") not in {"robusto", "replicado"}
    ]
    if include_negatives:
        neg_md = negative_report(artifacts)
        shutil.copy2(neg_md, assets_dir / "negative-report.md")
        (site / "negatives.html").write_text(
            _NEGATIVES_TEMPLATE.render(
                negatives=negatives,
                total_count=len(memory),
                css=_BASE_CSS,
            ),
            encoding="utf-8",
        )

    pilot_path = artifacts / "pilot-summary.json"
    pilot_data = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.exists() else {}
    queue_stats = InvestigationQueue(artifacts).stats() if (artifacts / "investigation_queue.db").exists() else {}
    budget_stats = BudgetTracker(artifacts).summary() if (artifacts / "budget_ledger.json").exists() else {}

    confirmed_in_mem = sum(1 for m in memory if m.get("confirmed"))
    mem_approval_rate = round(confirmed_in_mem / len(memory), 4) if memory else 0.0
    adv_rate = (
        queue_stats["adversarial_approval_rate"]
        if queue_stats.get("completed")
        else mem_approval_rate
    )

    metrics = {
        "published_at": datetime.now(timezone.utc).isoformat(),
        "hypotheses_tested": len(memory),
        "published_reports_count": len(published_items),
        "skipped_unapproved_count": len(skipped_unapproved),
        "blocked_tampered_count": len(blocked_tampered),
        "negative_hypotheses_count": len(negatives),
        "adversarial_approval_rate": adv_rate,
        "notebook_reproduction_rate": pilot_data.get("notebook_reproduction_rate"),
        "total_cost_usd": budget_stats.get("total_cost_usd", 0.0),
        "avg_cost_per_report_usd": budget_stats.get("avg_cost_per_investigation_usd", 0.0),
    }

    (site / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (site / "index.html").write_text(
        _INDEX_TEMPLATE.render(published=published_items, metrics=metrics, css=_BASE_CSS),
        encoding="utf-8",
    )

    return {
        "site_dir": str(site),
        "index_path": str(site / "index.html"),
        "published_ids": [p["hypothesis_id"] for p in published_items],
        "skipped_unapproved": skipped_unapproved,
        "blocked_tampered": blocked_tampered,
        "metrics": metrics,
    }
