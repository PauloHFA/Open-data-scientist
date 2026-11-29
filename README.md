# Open Data Scientist (`dados-abertos-agent`)

[![CI](https://github.com/PauloHFA/Open-data-scientist/actions/workflows/ci.yml/badge.svg)](https://github.com/PauloHFA/Open-data-scientist/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Cientista de dados autônomo e auditável para dados públicos brasileiros** (IBGE/SIDRA, OpenDATASUS/SINAN e INMET).

Um agente que testa dezenas de hipóteses em bases públicas inevitavelmente encontra correlações por acaso. Este projeto foi desenhado em torno de **disciplina estatística, segurança por isolamento e revisão humana obrigatória**: toda hipótese é pré-registrada com hash antes de ver resultados, toda execução de código gerado ocorre em sandbox sem rede, os p-valores passam por correção de múltiplos testes em família, um revisor adversário independente tenta refutar o achado — inclusive com um segundo modelo LLM — e **nada é publicado sem aprovação humana verificada por SHA-256**.

---

## Como o ciclo funciona

```mermaid
flowchart LR
    A["1. Coleta com Amostra Prévia<br/>(IBGE / OpenDATASUS / INMET)"] --> B["2. Painel DuckDB → Parquet<br/>+ Catálogo SHA-256"]
    B --> C["3. Pré-registro Imutável<br/>(Manual ou LLM)"]
    C --> D["4. Análise Estatística<br/>OLS · Empirical Bayes · Poisson/NegBin · FE UF"]
    D --> E["5. Correção BH em Família<br/>+ Replicação Multi-ano"]
    E --> F["6. Revisor Adversário<br/>(Reexecução + 2º Modelo com Veto)"]
    F --> G["7. Relatório + Forest Plot<br/>+ Notebook Verificado"]
    G --> H["8. Revisão & Aprovação Humana<br/>(dados-agent review / approve)"]
    H --> I["9. Site Estático + Relatório<br/>de Negativos (GitHub Pages)"]
```

---

## Selos de evidência e salvaguardas

### Selos de evidência

| Selo | Critério | O que autoriza |
| :--- | :--- | :--- |
| `exploratorio` | Associação inicial sem sobrevivência à correção BH, sensibilidade ou revisão adversária | Registro transparente no Relatório de Negativos |
| `robusto` | `p_BH < alpha`, direção compatível com pré-registro, estável em `< p95`, Empirical Bayes, GLM Poisson, HC3 e leave-one-out | Candidato à revisão humana |
| `replicado` | Cumpre todos os critérios de `robusto` **e** replica direção + significância (OLS e HC3) em outro período ou segunda base | Candidato prioritário à revisão humana |

> **Regra obrigatória:** nenhum selo — nem mesmo `replicado` — autoriza conclusão causal ou recomendação clínica/de saúde pública. Dados municipais estão sujeitos à **falácia ecológica**.

### Salvaguardas implementadas

| Risco | Proteção no código |
| :--- | :--- |
| **p-hacking / HARKing** | Pré-registro imutável com `created_at`, `seed`, `data_sha256` e `spec_sha256` ([preregistration.py](src/dados_abertos_agent/preregistration.py)) |
| **Falsos positivos em múltiplos testes** | Benjamini-Hochberg recalculado sobre **toda a família** em `hypothesis_memory.json`, com rebaixamento automático se o q-valor ultrapassar `alpha` ([memory.py](src/dados_abertos_agent/memory.py)) |
| **Instabilidade em municípios pequenos** | Suavização **Empirical Bayes (Marshall)** + modelos de contagem **Poisson e Binomial Negativa** com `offset=log(populacao)` ([analysis.py](src/dados_abertos_agent/analysis.py)) |
| **Privacidade / reidentificação** | Supressão automática de contagens `< 10` aplicada nos modelos, nos gráficos PNG e nas células dos notebooks ([reporting.py](src/dados_abertos_agent/reporting.py)) |
| **Viés de variável omitida / colinearidade** | Efeitos fixos de UF (`C(uf)`), erros clusterizados por UF, primeiras diferenças em painel, distância de Cook, leave-one-out, VIF e crítica de **segundo modelo adversário** com poder exclusivo de veto ([adversarial.py](src/dados_abertos_agent/adversarial.py), [adversarial_llm.py](src/dados_abertos_agent/agent/adversarial_llm.py)) |
| **Código gerado não confiável** | Validação estática AST bloqueando rede/shell/`eval`/`exec` + execução em contêiner Docker `--network none --read-only --cap-drop ALL --security-opt no-new-privileges` como usuário não-root ([sandbox.py](src/dados_abertos_agent/sandbox.py), [Dockerfile](Dockerfile)) |
| **Custo descontrolado de LLMs** | `BudgetTracker` com tetos diário e por investigação + fila SQLite retomável (`budget_paused` → `--resume-paused`) ([budget.py](src/dados_abertos_agent/llm/budget.py), [queue.py](src/dados_abertos_agent/agent/queue.py)) |
| **Publicação indevida ou adulteração** | `dados-agent publish` publica **apenas** relatórios com aprovação humana em `approvals.json` **e** SHA-256 intacto; qualquer edição pós-aprovação bloqueia a publicação ([publisher.py](src/dados_abertos_agent/publisher.py)) |

---

## Instalação

### Requisitos
- Python **3.11+**
- Docker *(opcional, recomendado para o modo sandbox de produção)*

```powershell
git clone https://github.com/PauloHFA/Open-data-scientist.git
cd Open-data-scientist

python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install -e ".[test]"
```

Verifique a instalação rodando toda a suíte de testes:

```powershell
python -m pytest -v
```

---

## Guia de uso (passo a passo)

### 1. Coleta de dados públicos (licença + amostra obrigatória antes do download)

Os conectores em `src/dados_abertos_agent/connectors/` validam licença/atribuição e **bloqueiam** `--full` caso não exista recibo de inspeção prévia da amostra:

```powershell
# 1) Inspecionar amostra e gerar recibo em data/raw/
dados-agent fetch ibge --preset populacao --uf SP --limit 20
dados-agent fetch datasus --input-file caminho/sinan_dengue.csv --limit 50
dados-agent fetch inmet --input-file caminho/inmet_estacao.csv --cod-ibge 3550308 --limit 50

# 2) Coleta completa (exige o recibo criado no passo 1)
dados-agent fetch ibge --preset populacao --uf SP --full
```

### 2. Unificação municipal com DuckDB → Parquet

Normaliza códigos IBGE de 6 dígitos (DATASUS) ↔ 7 dígitos com dígito verificador (IBGE), faz o cruzamento em SQL DuckDB e gera `catalog.json` com dicionário de variáveis e taxa de match:

```powershell
dados-agent build-panel `
  --dengue data/raw/opendatasus_dengue.parquet `
  --ibge data/raw/ibge_sidra.parquet `
  --clima data/raw/inmet_clima.parquet `
  --output data/derived/dengue_municipal_panel.parquet
```

### 3. Investigação individual e replicação

```powershell
# Perfilamento de CSV ou Parquet
dados-agent catalog data/sample/dengue_municipal_multiyear.csv

# Investigacao completa com replicacao temporal automatica (2022 -> 2023)
dados-agent investigate data/sample/dengue_municipal_multiyear.csv --hypothesis dengue_saneamento
dados-agent investigate data/sample/dengue_municipal_multiyear.csv --hypothesis dengue_clima

# Replicacao explicita em uma segunda base
dados-agent investigate base_2022.parquet --hypothesis dengue_saneamento --replication-data base_2023.parquet

# Outros dominios suportados (--domain: dengue, csap_internacoes, ideb_educacao, trabalho_formal)
dados-agent investigate dados_ideb.parquet --hypothesis minha_hipotese --domain ideb_educacao

# Gerar relatorio consolidado de hipoteses negativas/refutadas
dados-agent negatives
```

Cada investigação gera em `artifacts/`:
- `<id>.json` — pré-registro imutável
- `<id>-result.json` — métricas completas (OLS, HC3, `< p95`, Empirical Bayes, Poisson, Binomial Negativa, Efeitos Fixos UF, Cook's D, LOO, VIF, replicação)
- `<id>.md` e `<id>.ipynb` — relatório e notebook reproduzível
- `<id>.png` e `<id>_forest.png` — dispersão (com supressão `< 10`) e *forest plot* de robustez

### 4. Modo autônomo com LLMs, fila retomável e orçamento

Funciona offline com `--provider heuristic` (zero custo) ou com provedores reais via variáveis de ambiente (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`):

```powershell
# Propor hipoteses ineditas (evitando repeticoes da memoria) e enfileirar no SQLite
dados-agent propose data/sample/dengue_municipal_multiyear.csv --count 3 --provider heuristic

# Processar/retomar a fila com segundo modelo adversario e controle de orcamento
dados-agent run-queue `
  --provider heuristic `
  --adversarial-provider heuristic `
  --daily-budget 5.0 `
  --per-job-budget 1.0

# Exemplo com dois modelos distintos em nuvem + geracao/depuracao de codigo em sandbox Docker:
# $env:OPENAI_API_KEY="..."; $env:ANTHROPIC_API_KEY="..."
dados-agent run-queue `
  --provider openai --model gpt-4.1-mini `
  --adversarial-provider anthropic --adversarial-model claude-3-5-sonnet-latest `
  --with-codegen --sandbox-mode docker --max-attempts 3

# Consultar telemetria da fila, custo medio e taxa de aprovacao adversaria
dados-agent status
```

### 5. Rodada piloto (20 hipóteses), revisão humana e site estático

```powershell
# Rodar piloto completo de 20 hipoteses + verificacao executavel de todos os notebooks
dados-agent pilot data/sample/dengue_pilot_panel.csv --count 20 --output-dir artifacts/pilot

# Verificar reproducao de um notebook especifico
dados-agent verify-notebook artifacts/pilot/dengue_saneamento.ipynb

# Revisao humana interativa (lista por forca de evidencia e registra aprovacoes em approvals.json)
dados-agent review --output-dir artifacts/pilot --reviewer "Seu Nome"

# Ou aprovacao direta via CLI (--allow-exploratory obrigatorio para selo exploratorio)
dados-agent approve dengue_saneamento --reviewer "Seu Nome" --notes "Verificado" --output-dir artifacts/pilot

# Gerar site estatico em site/ (publica apenas relatorios aprovados com SHA-256 integro + negativos + metricas)
dados-agent publish --output-dir artifacts/pilot --site-dir site
```

---

## Reprodução em Sandbox Docker

```powershell
dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_saneamento --sandbox
```

Ou diretamente com Docker (rede desativada, filesystem somente leitura, usuário não-root, `cap-drop=ALL`, limites de CPU/RAM/PIDs):

```powershell
docker build -t dados-abertos-agent .
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges `
  --tmpfs /tmp:rw,noexec,nosuid,size=64m --memory 1g --cpus 1 --pids-limit 128 `
  -v "${PWD}/artifacts:/output:rw" dados-abertos-agent
```

---

## Estrutura do projeto

```text
.
├── .github/workflows/          # CI (pytest + sandbox Docker) e deploy GitHub Pages
├── data/sample/                # Amostras reproduziveis (simples, multi-ano e piloto 20 indicadores)
├── docs/                       # Plano de implementacao
├── src/dados_abertos_agent/
│   ├── domains.py              # Registro multi-dominio (dengue, CSAP, IDEB, trabalho formal)
│   ├── catalog.py              # Profiling CSV/Parquet via DuckDB
│   ├── preregistration.py      # Pre-registro imutavel com SHA-256 e seed
│   ├── analysis.py             # OLS, Empirical Bayes, Poisson, NegBin, FE UF, FD, BH, replicacao
│   ├── adversarial.py          # Revisor adversario deterministico (HC3, LOO, cluster UF, VIF)
│   ├── memory.py               # Memoria persistente, BH em familia, aprovacoes e negativos
│   ├── reporting.py            # Markdown Jinja2, scatter, Forest Plot e notebook .ipynb
│   ├── notebook_runner.py      # Executor isolado para taxa de reproducao de notebooks
│   ├── pilot.py                # Gerador e executor da rodada piloto de 20 hipoteses
│   ├── publisher.py            # Gerador de site estatico com HTML semantico e trava SHA-256
│   ├── sandbox.py              # Guarda AST + execucao Docker endurecida
│   ├── pipeline.py             # Unificacao municipal DuckDB -> Parquet
│   ├── cli.py                  # CLI unificada (dados-agent)
│   ├── connectors/             # IBGE SIDRA, OpenDATASUS/SINAN e INMET
│   ├── llm/                    # Provedores OpenAI/Anthropic/Gemini/Heuristic e BudgetTracker
│   └── agent/                  # Gerador de hipoteses, codegen, 2o modelo adversario, fila SQLite e orquestrador
├── tests/                      # Suíte completa (test_core, test_phase2..5)
├── pendencias.md               # Backlog transparente de evolucoes futuras
├── requirements.md             # Requisitos funcionais e de seguranca
└── LICENSE                     # MIT
```

---

## Próximos passos e pendências

Veja o backlog atualizado em [pendencias.md](pendencias.md) (coleta ao vivo `bootstrap-dengue`, integração opcional PySUS, mapas coropléticos IBGE, autocorrelação espacial Moran's I, feed RSS e interface web local de revisão).
