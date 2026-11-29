# Open Data Scientist (`dados-abertos-agent`)

Agente auditavel para investigar relacionamentos em dados publicos municipais
(IBGE/SIDRA, OpenDATASUS/SINAN e INMET), com pre-registro imutavel, rigor estatistico,
revisao adversaria, replicacao temporal e aprovacao humana obrigatoria.

## Requisitos

- Python 3.11+
- Docker opcional para o modo sandbox

## Instalacao

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install -e ".[test]"
```

## Uso

### 1. Coleta de dados publicos (amostra obrigatoria antes do download completo)

```powershell
# Inspecao obrigatoria de amostra + validacao de licenca (salva recibo em data/raw/)
dados-agent fetch ibge --preset populacao --uf SP --limit 20
dados-agent fetch datasus --input-file caminho/sinan_dengue.csv --limit 50
dados-agent fetch inmet --input-file caminho/inmet_estacao.csv --cod-ibge 3550308 --limit 50

# Download/ingestao completa (exige o recibo da amostra previa)
dados-agent fetch ibge --preset populacao --uf SP --full
```

### 2. Unificacao municipal em Parquet (DuckDB)

```powershell
dados-agent build-panel `
  --dengue data/raw/opendatasus_dengue.parquet `
  --ibge data/raw/ibge_sidra.parquet `
  --clima data/raw/inmet_clima.parquet `
  --output data/derived/dengue_municipal_panel.parquet
```

### 3. Investigacao auditavel, replicacao e aprovacao humana

```powershell
# Profiling do catalogo de dados (CSV ou Parquet via DuckDB)
dados-agent catalog data/sample/dengue_municipal_multiyear.csv

# Pre-registro imutavel, OLS + Empirical Bayes + GLM Poisson + BH + revisor adversario + replicacao multi-ano
dados-agent investigate data/sample/dengue_municipal_multiyear.csv --hypothesis dengue_saneamento
dados-agent investigate data/sample/dengue_municipal_multiyear.csv --hypothesis dengue_clima

# Ou replicacao explicita em segunda base
dados-agent investigate base_2022.parquet --hypothesis dengue_saneamento --replication-data base_2023.parquet

# Relatorio de negativos
dados-agent negatives

# Aprovacao humana auditavel (exige --allow-exploratory para achados exploratorios)
dados-agent approve dengue_saneamento --reviewer "Seu Nome" --notes "Revisado"
```

### 4. Modo Autonomo com LLMs, Fila Retomavel e Orcamento

```powershell
# Propor hipoteses ineditas a partir do catalogo e enfileirar com pre-registro imutavel
dados-agent propose data/sample/dengue_municipal_multiyear.csv --count 3 --provider heuristic

# Processar/retomar a fila com segundo modelo adversario e controle de orcamento
dados-agent run-queue --provider heuristic --adversarial-provider heuristic --daily-budget 5.0 --per-job-budget 1.0

# Usando modelos distintos reais (ex: OpenAI primario + Anthropic adversario)
# $env:OPENAI_API_KEY="..."; $env:ANTHROPIC_API_KEY="..."
dados-agent run-queue --provider openai --model gpt-4.1-mini --adversarial-provider anthropic --adversarial-model claude-3-5-sonnet-latest --with-codegen

# Consultar metricas de fila, custo medio e taxa de aprovacao adversaria
dados-agent status
```

### 5. Rodada Piloto (20 hipoteses), Verificacao de Notebooks e Site Estatico

```powershell
# Rodar piloto completo de 20 hipoteses com verificacao de reproducao dos notebooks
dados-agent pilot data/sample/dengue_pilot_panel.csv --count 20 --output-dir artifacts/pilot

# Verificar reproducao de um notebook especifico
dados-agent verify-notebook artifacts/pilot/dengue_saneamento.ipynb

# Aprovar manualmente os relatorios revisados (exige aprovacao humana antes de publicar)
dados-agent approve dengue_saneamento --reviewer "Seu Nome" --output-dir artifacts/pilot

# Gerar site estatico (publica somente relatorios aprovados com SHA-256 integro + relatorio de negativos + metricas)
dados-agent publish --output-dir artifacts/pilot --site-dir site
```

Os resultados ficam em `artifacts/` e incluem catalogo, pre-registro imutavel,
resultado estatistico, auditoria de aprovacoes, relatorio Markdown, grafico PNG
(com supressao de contagens `< 10`) e notebook reproduzivel.

## Reproducao e Sandbox Docker

```powershell
make reproduce
```

Execucao em sandbox sem rede, sistema de arquivos somente leitura e usuario nao-root:

```powershell
dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_saneamento --sandbox
```
