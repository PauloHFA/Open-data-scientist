# Pendencias e Evolucoes Futuras

Este documento registra com transparencia o que **ainda nao foi implementado ou depende de validacao em ambiente externo**, mantendo o backlog claro e priorizado.

## 1. Coleta ao vivo e snapshots reais de dados publicos

- [ ] **Comando `bootstrap-dengue` ao vivo**: automatizar em um unico passo a coleta real via APIs publicas (IBGE SIDRA + InfoDengue/OpenDATASUS + INMET), gravando snapshots datados com manifesto de licencas, hash SHA-256 e Parquet derivado pronto para analise de producao.
- [ ] **Integracao opcional com PySUS (`pip install .[datasus]`)**: conector dedicado para baixar arquivos `.dbc`/`.parquet` diretamente do FTP/OpenDATASUS (SINAN e SIH) com inspecao de amostra previa.
- [ ] **Conectores de novos dominios**:
  - **INEP** (IDEB e Censo Escolar)
  - **SICONFI / Portal da Transparencia** (receitas e despesas publicas municipais)
  - **CAGED / RAIS** (mercado de trabalho formal por municipio e setor)

## 2. Estatistica espacial e visualizacao avancada

- [ ] **Autocorrelacao espacial (Moran's I e modelos espaciais SAR/CAR)**: adicionar diagnostico opcional de dependencia espacial nos residuos municipais (com `libpysal`/`spreg` como extra opcional `[spatial]`) usando matriz de contiguidade municipal do IBGE.
- [ ] **Mapas coropleticos municipais/estaduais**: consumir malhas GeoJSON da API de Malhas do IBGE para gerar mapas de taxas suavizadas (Empirical Bayes) e residuos por UF/municipio nos relatorios e no site estatico.
- [ ] **Suporte a exportacao Quarto (`.qmd`)**: alem de Markdown e Jupyter `.ipynb`, adicionar renderizacao opcional em Quarto para publicacoes editoriais.

## 3. Validacao operacional e infraestrutura

- [ ] **Teste real do sandbox Docker no host Windows**: o workflow `.github/workflows/ci.yml` ja testa o conteiner endurecido (`--network none --read-only --cap-drop ALL`) em runner Linux no GitHub Actions; validar tambem localmente com Docker Desktop ativo no Windows (mapeamento de caminhos `-v`).
- [ ] **Calibracao de custo real em 10+ investigacoes com LLMs em nuvem**: executar rodada piloto real usando modelos distintos em nuvem (ex.: `openai:gpt-4.1-mini` como primario e `anthropic:claude-3-5-sonnet-latest` ou `gemini:gemini-2.5-pro` como revisor adversario) para medir custo real em USD/tokens e taxa de sobrevivencia adversaria em dados reais.
- [ ] **Ativacao do GitHub Pages no repositorio**: habilitar *Settings -> Pages -> Source: GitHub Actions* e rodar o workflow `Publish Static Site` apos aprovar os primeiros 5 relatorios reais do piloto.

## 4. Produto e distribuicao

- [ ] **Feed RSS / Newsletter "Descoberta da Semana"**: gerar `site/feed.xml` automaticamente no `dados-agent publish` apenas com relatorios aprovados por humano.
- [ ] **Lint e tipagem estatica no CI**: adicionar `ruff` e `mypy` ao `pyproject.toml` e ao workflow de CI.
- [ ] **Interface web local de revisao humana**: evoluir `dados-agent review` (hoje interativo via CLI) para um painel local opcional com visualizacao lado a lado dos graficos, codigo gerado e criticas do segundo modelo.
