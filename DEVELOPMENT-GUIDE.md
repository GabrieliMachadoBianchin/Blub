# Guia de Desenvolvimento do Blub

Este documento é para quem quer **entender, modificar ou estender** o Blub. Para saber o que é o Blub e como usá-lo, veja o [`README.md`](README.md).

> **Como ler este guia.** As seções já estão preenchidas com o que existe no projeto. Os pontos marcados com **`[A COMPLETAR]`** dependem de decisões da equipe (Gabi e Gabi) (licença, fluxo de Git, ambiente de *deploy*, etc.) e ficam como modelo para preencher.

## Índice

1. [Visão geral](#1-visão-geral)
2. [Configurar o ambiente](#2-configurar-o-ambiente)
3. [Estrutura do repositório](#3-estrutura-do-repositório)
4. [Arquitetura](#4-arquitetura)
5. [A gramática](#5-a-gramática)
6. [O módulo DSL em detalhe](#6-o-módulo-dsl-em-detalhe)
7. [A base de conhecimento](#7-a-base-de-conhecimento-knowledgejson)
8. [A IDE](#8-a-ide)
9. [Guias "como fazer"](#9-guias-como-fazer)
10. [Convenções de código](#11-convenções-de-código)
12. [Fluxo de trabalho com Git](#12-fluxo-de-trabalho-com-git)
13. [Depuração e problemas comuns](#13-depuração-e-problemas-comuns)
14. [Decisões de desenho](#14-decisões-de-desenho)
15. [Roadmap e trabalhos futuros](#roadmap-e-trabalhos-futuros)
17. [Autoria, contribuições e licença](#17-autoria-contribuições-e-licença)

---

## 1. Visão geral

O Blub tem duas partes que comunicam por uma fronteira simples (uma função Python):

- **DSL** (`DSL/`): linguagem declarativa para descrever *pipelines* de machine learning, com parser, analisador semântico e tradutor para Python/Colab.
- **IDE** (`IDE/`): aplicação web em Flask. Não contém lógica de machine learning: converte os cliques do usuário num programa Blub e delega tudo na DSL.

Princípios que guiam o desenho:

1. **A interface não escreve código, mas sim a DSL escreve.** Há um único local onde se decide que código Python é gerado.
2. **A CLI e a IDE usam o mesmo caminho** (`blub.translate`). Se funciona numa, funciona na outra.
3. **O conhecimento sobre algoritmos fica em dados** (`knowledge.json`), não espalhado pelo código.
4. **Ensinar faz parte do produto.** Cada erro, aviso e opção deve explicar o porquê.

**Stack:** Python 3.9+, [Lark](https://github.com/lark-parser/lark) (parser LALR), Flask, JavaScript sem *frameworks* nem *build*, o código gerado usa pandas, scikit-learn e Keras.

---

## 2. Configurar o ambiente

```bash
git clone https://github.com/GabrieliMachadoBianchin/Blub
cd Blub
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r IDE/requirements.txt    # flask + lark
```

Para executar o código gerado e os exemplos:

```bash
pip install pandas scikit-learn        # tensorflow só para redes neurais
```

**Rodar a IDE** (modo de desenvolvimento, com recarregamento automático):

```bash
cd IDE
python app.py                          # http://127.0.0.1:5000
```

**Correr a DSL na linha de comandos:**

```bash
cd DSL
python blub.py examples/iris.blub
```


---

## 3. Estrutura do repositório

```
Blub/
├── README.md
├── DEVELOPMENT-GUIDE.md
├── DSL/
│   ├── blub.lark            gramática (terminais e regras)
│   ├── blub.py              AST, parser, semântica, tradutor, CLI
│   ├── knowledge.json       algoritmos, métricas, conceitos, quiz
│   └── examples/            iris.csv, iris.blub e saídas geradas
└── IDE/
    ├── app.py               servidor Flask (API JSON)
    ├── config.py            
    ├── requirements.txt
    ├── templates/index.html esqueleto da página
    └── static/
        ├── css/theme.css    variáveis de aparência
        ├── css/style.css    estrutura e componentes
        └── js/app.js        estado, vistas por etapa, chamadas à API
```

A IDE importa a DSL com `sys.path.insert(0, "../DSL")` (ver topo de `IDE/app.py`). **`[A COMPLETAR]`** Se o projeto vier a ser distribuído como pacote (`pip install`), substituir isto por um pacote Python instalável.

---

## 4. Arquitetura

```
┌──────────────── Navegador ─────────────────┐        ┌──────────── Servidor Flask ───────────┐
│ app.js                                     │  JSON  │ app.py                                │
│  state ─► project() ─► scheduleCompile() ──┼───────►│  /api/compile                         │
│  views por etapa (h() cria o DOM)          │◄───────┼──  project_to_source()                │
│  updateLive(): avisos, programa, botões    │        │    translate() ◄── knowledge.json     │
└────────────────────────────────────────────┘        └───────────────────┬───────────────────┘
                                                                          │ import blub
                                           ┌──────────────────────────────▼──────────────────┐
                                           │ DSL/blub.py                                     │
                                           │ parse ► analyze ► generate ► to_python/notebook │
                                           └─────────────────────────────────────────────────┘
```

### Fluxo de dados

1. O usuário clica → `app.js` atualiza o objeto `state`.
2. `project()` transforma o `state` num JSON (ver [§8.3](#83-o-json-do-projeto)).
3. Após 250 ms sem novos cliques (*debounce*), `compile()` faz `POST /api/compile` com o projeto e o perfil do CSV.
4. `app.py` chama `blub.project_to_source()` (JSON → texto Blub) e depois `blub.translate()`.
5. A resposta (`ok`, `source`, `diagnostics`, `python`, `notebook`) volta ao navegador, `updateLive()` atualiza a interface.

### Responsabilidades por camada

| Camada | Faz | Não faz |
|---|---|---|
| `app.js` | Estado, ecrãs, chamadas à API, descarregar ficheiros | Validar ou gerar código |
| `app.py` | Receber CSV/JSON, chamar a DSL, devolver JSON | Lógica de machine learning |
| `blub.py` | Parsing, semântica, geração de código | Executar o treino |
| `knowledge.json` | Regras e textos por algoritmo/métrica | Lógica |

---

## 5. A gramática

Está em [`DSL/blub.lark`](DSL/blub.lark). O Lark usa uma notação própria baseada em EBNF.

### Como ler

- **Regras** (minúsculas): `dataset: "dataset" ID "from" STRING "{" ds_prop* "}"`.
- **Terminais** (maiúsculas): `ID`, `INT`, `FLOAT`, `STRING`, `ALGORITHM`, etc.
- `*`, `+`, `?`: zero ou mais, um ou mais, opcional.
- Literais entre aspas nas regras (`"dataset"`) são palavras-chave e **não aparecem na árvore**, terminais com nome são mantidos.
- `?regra`: regra *inline*, substituída pelo único filho (evita nós redundantes).
- `-> nome`: *alias*, dá nome à produção e é o nome do método no `Transformer` (ex.: `scope_all`, `scope_column`).
- `FLOAT.2`: terminal com prioridade 2 (para `0.8` não ser lido como `0`).
- `%ignore`: espaços, quebras de linha e comentários `# ...`.

### Pontos sutis

- **Parser LALR(1) com lexer contextual** (`parser="lalr"`): em cada ponto só são consideradas as palavras-chave válidas ali. Por isso uma coluna chamada `model` é aceita onde se espera um nome de coluna. A ambiguidade subsiste onde ambos são válidos (ex.: uma coluna chamada `all` num `scope`, a palavra-chave ganha). A interface contorna isto escrevendo sempre os nomes de colunas entre aspas.
- **`?col: ID | STRING`**: nomes de colunas com espaços ou acentos escrevem-se entre aspas.
- **`propagate_positions=True`** no `Lark.open(...)` é o que dá a linha (`meta.line`) a cada nó.

### Alterar a gramática, checklist

1. Editar `blub.lark`.
2. Se criou uma regra nova: criar o dataclass e o método no `ToAST` (nome igual ao da regra ou do *alias*).
3. Se criou um terminal com alternativas (como `ALGORITHM`), acrescentar a mensagem amigável em `_TERM_NAMES`.
4. Atualizar `analyze()` (validação) e `CodeGen` (geração).
5. Atualizar `project_to_source()` e a interface, se a IDE deve produzir a nova construção.
6. Atualizar a gramática no resumo no README.

---

## 6. O módulo DSL em detalhe

[`DSL/blub.py`](DSL/blub.py) está dividido em seções numeradas nos comentários.

### 6.1 API pública

| Função / classe | Entrada → saída | Usada por |
|---|---|---|
| `parse(source)` | texto → `Program` (lança `BlubSyntaxError`) | `translate`, CLI |
| `analyze(program, profile, kb)` | AST → `list[Diagnostic]` | `translate` |
| `generate(program, kb)` | AST → `Bundle` | `translate` |
| `to_python(bundle)` / `to_notebook(bundle)` | `Bundle` → texto | `translate` |
| **`translate(source, profile)`** | texto → `Result` | CLI, IDE |
| `project_to_source(project)` | dict da IDE → texto Blub | IDE |
| `profile_csv(path)` / `profile_csv_text(text)` | CSV → perfil (dict) | CLI, IDE |
| `algorithm_compatibility(task, profile, normalize)` | → nível e motivos por algoritmo | IDE (cartões) |
| `main()` | argumentos da CLI → código de saída | linha de comandos |

### 6.2 AST

Dataclasses simples: `Dataset`, `Preprocess` (com `FillMissing`, `Normalize`, `Encode`, `Split`), `Model` (com `Setting`, `Layer`), `Train`, `Evaluate`, `Export`, `Program`. Todos guardam `line`.

### 6.3 `ToAST` (ações semânticas)

Subclasse de `lark.Transformer` decorada com `@v_args(inline=True, meta=True)`: cada método tem a assinatura `(self, meta, *filhos)`. Os tokens chegam como `Token` (subclasse de `str`), `_value()` e `_col()` convertem-nos para Python.

### 6.4 Erros de sintaxe

`parse()` apanha `UnexpectedInput` e converte-o (`_syntax_error`) em `BlubSyntaxError(message, line, column, context)`. As mensagens usam `_TERM_NAMES` para traduzir nomes técnicos de *tokens* ("`COLON`" → "':'").

### 6.5 Perfil do CSV

`profile_csv_text` devolve:

```json
{
  "n_rows": 150,
  "columns": { "species": {"dtype": "categorical", "missing": 0, "unique": 3} },
  "preview": { "columns": ["..."], "rows": [["..."]] },
  "path": "iris.csv"
}
```

Uma coluna é `numeric` se todos os valores não vazios forem números, valores como `""`, `NA`, `NaN`, `null`, `None`, `N/A` contam como em falta. Deteta o separador (`,`, `;` ou tab).

### 6.6 Analisador semântico

`analyze()` devolve `Diagnostic(level, message, line, hint)`, com `level` em `error`, `warning` ou `info`. Qualquer `error` impede a geração de código. Grupos de regras (por ordem no código):

1. **Estrutura:** um só `dataset` e é o primeiro, um só `preprocess`, um só `split`.
2. **Dataset:** tarefa e alvo presentes, colunas existem (com sugestão "Quis dizer…?"), regressão exige alvo numérico, classificação com alvo numérico de muitos valores gera aviso.
3. **Pré-processamento:** colunas existem e são numéricas, `split` soma 1.
4. **Modelos:** nome válido e único, algoritmo compatível com a tarefa, parâmetros (tipo, intervalo, escolhas), camadas da rede neural coerentes com o número de classes.
5. **Dados vs. pré-processamento:** valores em falta sem tratamento (erro), categorias sem `encode` (erro), falta de normalização (aviso/dica), poucos exemplos (aviso).
6. **Treino/avaliação/exportação:** `train` antes de `evaluate`, métricas compatíveis com a tarefa, extensão do ficheiro de `export`.

Os diagnósticos são ordenados por linha. Sem perfil do CSV (`profile=None`) as verificações que dependem dos dados são ignoradas.

### 6.7 Gerador de código

`CodeGen` percorre `program.statements` e despacha para `gen_<tipo>` (por `getattr`). Estado interno relevante: `imports`, `blocks`, `models`, `split_done`, `label_encoded`.

- **Ordem do pré-processamento** (`gen_preprocess`): remover linhas (`drop`) → `get_dummies` (encode) → `train_test_split` → preencher/normalizar **com estatísticas do treino**. Sem `preprocess`, `ensure_split()` gera uma divisão 80/20, semente 42.
- **Agrupamento:** não há divisão, `X_train = X`.
- **Redes neurais:** Keras `Sequential`. A função de perda depende da última camada (`binary_crossentropy` para 1 unidade, `sparse_categorical_crossentropy` para várias, `mse` na regressão), as etiquetas de classificação passam por `LabelEncoder`.
- **Reprodutibilidade:** `random_state=42` (árvores, florestas, K-means) e `keras.utils.set_random_seed(42)`.
- **Compatibilidade:** o código gerado evita *f-strings* com aspas aninhadas, para funcionar no Python do Colab (3.10/3.11). Foi validado com `ast.parse(..., feature_version=(3, 9))`.
- **Nomes reservados:** `RESERVED_NAMES` + palavras-chave Python + *builtins* não podem ser nomes de modelos (evita conflitos com variáveis geradas como `X`, `df`, `scaler`).

`to_python()` junta imports ordenados e os blocos com cabeçalhos, `to_notebook()` produz nbformat 4.4 com uma célula de texto e uma de código por bloco.

### 6.8 CLI

`main()`: lê o `.blub` → `parse()` para descobrir o caminho do CSV → `profile_csv()` se o ficheiro existir ao lado do programa → `translate()` → imprime diagnósticos (`ficheiro:linha: nível: mensagem`) → escreve os `export`. Código de saída `1` se houver erros.

---

## 7. A base de conhecimento (`knowledge.json`)

| Chave | Conteúdo |
|---|---|
| `tasks` | `{ classification\|regression\|clustering: {label, help} }` |
| `algorithms` | por algoritmo: ver abaixo |
| `metrics` | `{ nome: {label, tasks[], help} }` |
| `concepts` | lista `{id, title, text}`. **A IDE usa os `id` `split`, `scaling` e `missing` na etapa Pré-processamento.** Não os remover |
| `quiz` | lista `{q, options[], answer (índice), why}` |

Campos de cada algoritmo:

| Campo | Significado                                                                                                                                                                                         |
|---|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `label` | Nome mostrado ao usuário                                                                                                                                                                            |
| `tasks` | Tarefas suportadas                                                                                                                                                                                  |
| `scaling` | `not_needed`, `recommended` (dica) ou `required` (aviso)                                                                                                                                            |
| `min_rows` | Nº mínimo recomendado de linhas (gera aviso abaixo disto)                                                                                                                                           |
| `needs_target` | `false` para algoritmos sem alvo (K-means). Informativo: hoje a regra vem da tarefa (`clustering`), e o código ainda não lê este campo                                                              |
| `params` | `{ nome: {type: int\|float\|string, default, min, max, choices?, sklearn?, help} }`. O campo `sklearn` é o nome do argumento no scikit-learn, sem ele (redes neurais) o parâmetro é tratado à parte |
| `learn` | `summary`, `when`, `caution` (mostrados na etapa Aprender e nos cartões)                                                                                                                            |

---

## 8. A IDE

### 8.1 Backend (`IDE/app.py`)

| Rota | Método | Pedido | Resposta                                                                       |
|---|---|---|--------------------------------------------------------------------------------|
| `/` | GET | - | Página (`index.html`) com `app_name`, `tagline`, `theme_file`, `default_theme` |
| `/api/knowledge` | GET | - | Conteúdo de `knowledge.json`                                                   |
| `/api/upload` | POST | `multipart/form-data` com `file` | Perfil do CSV (o ficheiro **não** é guardado), 400 se vazio                    |
| `/api/sample` | GET | - | Perfil do `iris.csv` de exemplo                                                |
| `/api/sample.csv` | GET | - | Download do `iris.csv`                                                         |
| `/api/compat` | POST | `{task, profile, normalize}` | `{algoritmo: {label, level, reasons[]}}`                                       |
| `/api/compile` | POST | `{project, profile}` | `{ok, source, python, notebook, diagnostics[]}`                                |

Notas: `app.json.sort_keys = False` mantém a ordem das colunas do CSV (a IDE usa a última coluna como alvo sugerido). O limite de upload vem de `config.MAX_UPLOAD_MB`. A leitura do CSV tenta `utf-8-sig` e depois `latin-1`.

### 8.2 Frontend (`static/js/app.js`)

Sem *frameworks*. Peças principais:

- **`state`**: único objeto de estado (`step`, `profile`, `dataset`, `pre`, `models`, `metrics`, `result`).
- **`h(tag, attrs, ...filhos)`**: cria elementos DOM (atributos `onxxx` viram *event listeners*).
- **`VIEWS`**: um objeto `{ id da etapa: função }`, cada função devolve o DOM da etapa.
- **`render()`**: reconstrói o centro da página, **`updateLive()`** atualiza só os painéis laterais, o estado dos botões e o *stepper* (sem perder o foco dos campos).
- **`scheduleCompile()` / `compile()`**: validação com *debounce*.
- Estrutura do *stepper*: array `STEPS`.

### 8.3 O JSON do projeto

É o que `project()` envia e `project_to_source()` converte em texto Blub:

```json
{
  "dataset": {"name": "iris", "path": "iris.csv", "target": "species",
              "task": "classification", "features": null},
  "preprocess": {
    "fill": [{"scope": "numeric", "method": "mean"}],
    "normalize": "numeric",
    "encode": false,
    "split": {"train": 0.8, "test": 0.2, "seed": 42}
  },
  "models": [{"name": "floresta1", "algorithm": "random_forest",
              "params": {"trees": 100}, "layers": []}],
  "train": ["floresta1"],
  "evaluate": [{"model": "floresta1", "metrics": ["accuracy", "f1"]}],
  "exports": [{"format": "python", "path": "iris.py"},
              {"format": "colab", "path": "iris.ipynb"}]
}
```

`scope` é `"all"`, `"numeric"` ou o nome de uma coluna, `layers` só se usa em redes neurais (`{units, activation}`).

### 8.4 Sistema de temas

- `theme.css` define apenas **variáveis** (`--color-*`, `--font-*`, `--radius`, `--space`, larguras) e um bloco `[data-theme="dark"]`.
- `style.css` usa só essas variáveis. Nunca escreva cores fixas no `style.css`.
- O tema escolhido é guardado em `localStorage` (`blub-theme`).
- `config.THEME_FILE` permite trocar o ficheiro de tema sem tocar no HTML.

---

## 9. Guias "como fazer"

### 9.1 Adicionar um algoritmo

1. **`knowledge.json`** → `algorithms`: acrescente a entrada (`label`, `tasks`, `scaling`, `min_rows`, `params`, `learn`).
2. **`blub.lark`** → terminal `ALGORITHM`: acrescente o nome.
3. **`blub.py`** → dicionário `SKLEARN`: `(módulo, classe de classificação, classe de regressão, argumentos fixos)`. Se o algoritmo precisar de tratamento especial (como K-means ou a rede neural), ajuste `gen_model`, `gen_train` e `gen_evaluate`.
4. **`app.js`** → dicionário `SHORT` (prefixo do nome automático do modelo).
5. Teste: crie um `.blub` de exemplo e confirme que o código gerado executa.

### 9.2 Adicionar uma métrica

1. `knowledge.json` → `metrics`.
2. `blub.lark` → terminal `METRIC`.
3. `blub.py` → `METRIC_FUNC` (ou um ramo próprio em `gen_evaluate`, como a silhueta).
4. Nada a fazer na IDE: a lista de métricas vem do `knowledge.json`.

### 9.3 Adicionar uma função de ativação

`blub.lark` (`ACTIVATION`), `_TERM_NAMES["ACTIVATION"]` em `blub.py` e a lista de opções em `modelEditor()` no `app.js`.

### 9.4 Adicionar um passo de pré-processamento

1. `blub.lark`: nova regra e entrada em `?prep_op`.
2. `blub.py`: dataclass, método em `ToAST`, validação em `analyze()`, geração em `gen_preprocess()` (respeitando a ordem: antes ou depois da divisão) e `project_to_source()`.
3. `app.js`: controlo em `viewPre()` e o campo correspondente em `project()`.

### 9.5 Adicionar uma etapa à IDE

Acrescente `{id, label}` a `STEPS`, escreva a função da vista e registe-a em `VIEWS`.

### 9.6 Gerar para outra linguagem ou biblioteca

O ponto de extensão é `CodeGen`: crie uma classe análoga (`gen_*`) e uma função `to_<formato>`. 

---


## 10. Convenções de código

- **Python:** PEP 8, comentários e mensagens ao usuário em português, nomes de código em inglês ou em português simples, mas coerentes. Funções privadas com `_`.
- **Mensagens ao usuário:** dizem *o que* está errado, *onde* (linha) e *como corrigir* (`hint`). Evitar jargão sem explicação.
- **Nomes de modelos e colunas escritas pela IDE:** só ASCII e `_` para modelos, colunas sempre entre aspas.
- **JavaScript:** sem dependências externas, DOM criado com `h()`, nada de estilos *inline* com cores (usar variáveis do tema).
- **CSS:** cores, fontes e raios só em `theme.css`.
- **`[A COMPLETAR]`** Formatadores (`black`, `ruff`), *linters* e *pre-commit*.
- **`[A COMPLETAR]`** modularização do código

---

## 11. Fluxo de trabalho com Git

**`[A COMPLETAR]`** Modelo sugerido:

- Ramo principal: `main` (sempre funcional).
- Ramos de funcionalidade: `feature/<nome-curto>`, correções: `fix/<nome-curto>`.
- Mensagens de *commit* curtas e no imperativo ("Adiciona métrica X").
- *Pull requests* com descrição do que mudou e de como testar.
- Não versionar: `.venv/`, `__pycache__/`, ficheiros de dados pessoais.

Exemplo de `.gitignore`:

```
.venv/
__pycache__/
*.pyc
.DS_Store
```

---

## 12. Depuração e problemas comuns

| Sintoma | Causa provável | O que fazer                                         |
|---|---|-----------------------------------------------------|
| `ModuleNotFoundError: lark` | Dependências não instaladas | `pip install -r IDE/requirements.txt`               |
| `aviso: dataset não encontrado` (CLI) | O caminho do `dataset ... from "..."` é relativo à pasta do `.blub` | Pôr o CSV ao lado do programa ou corrigir o caminho |
| Erro de sintaxe com `esperava ':'` | Falta `:` em `target`, `task` ou parâmetros | Seguir a linha e coluna indicadas                   |
| Cartões todos amarelos/vermelhos | Tarefa ou alvo mal escolhidos, ou falta de normalização | Rever as etapas Dados e Pré-processamento           |
| Botões de exportar desativados | O programa tem erros | Ler o painel Avisos                                 |
| Colunas na ordem errada na IDE | `sort_keys` ativo no JSON | Manter `app.json.sort_keys = False`                 |
| Letras diferentes do esperado | Sem internet: o Google Fonts não carrega | Normal, use fontes locais em `theme.css`            |
| `KeyError`/`TypeError` no script gerado | Coluna com nome especial ou tipos mistos no CSV | Verificar o perfil na etapa Dados                   |
| Notebook pede ficheiro no Colab | É esperado: a primeira célula carrega o CSV | Escolher o CSV na janela que aparece                |

**Dica:** para ver exatamente o que a IDE enviou à DSL, abra "Ver programa Blub" e experimente guardá-lo como `.blub` e correr `python blub.py ficheiro.blub --check`.

---

## 13. Decisões de desenho

| Decisão | Motivo                                                                                                     |
|---|------------------------------------------------------------------------------------------------------------|
| A interface gera um programa Blub em vez de gerar Python diretamente | Um único ponto de validação e geração, o `.blub` serve para guardar o projeto e para a CLI                 |
| Lark em vez de PLY | Gramática num só ficheiro e notação mais legível, lexer contextual, `Transformer` para as ações semânticas |
| Base de conhecimento em JSON | Facilita acrescentar/ajustar algoritmos e textos sem mexer na lógica                                       |
| Preencher e normalizar depois da divisão, com estatísticas do treino | Evita fuga de informação (*data leakage*)                                                                  |
| O Blub gera código mas não o executa | Mantém a IDE leve e segura (sem executar código arbitrário no servidor) e o usuário aprende com o código   |
| Sementes fixas | Resultados reproduzíveis, importantes para ensinar                                                         |
| JavaScript sem *framework* | Menos dependências e nenhum passo de *build*, a base de código é pequena                                   |
| Estado da interface em JSON | Mantém a IDE desacoplada da sintaxe da DSL                                                                 |

### 14. Limitações atuais

Ver a seção "Limitações conhecidas" do [`README.md`](README.md#limitações-conhecidas).

---

## Roadmap e trabalhos futuros

Lista de ideias, organizada por tema, com prioridade sugerida (**A** alta, **M** média, **B** baixa). Ajustar prioridades e acrescentar datas ou responsáveis.

### Linguagem e tradutor

| Ideia | Prioridade |
|---|---|
| Mais algoritmos (Naive Bayes, Gradient Boosting, Regressão Ridge/Lasso, DBSCAN) | M |
| Validação cruzada (`cross_validate k 5`) e métricas por *fold* | A |
| Ajuste de hiperparâmetros (`tune ... grid`) | M |
| Divisão estratificada para classificação | A |
| Métricas e relatórios: matriz de confusão, curva ROC, importância das variáveis | M |
| Vários *datasets* e mais do que um bloco `preprocess` | B |
| Seleção e criação de variáveis (*feature engineering*) | B |
| Outros destinos de geração (PyTorch, R) | B |
| Ler `.blub` com avisos de compatibilidade entre versões da linguagem | B |

### IDE

| Ideia                                                                                              | Prioridade |
|----------------------------------------------------------------------------------------------------|---|
| Reabrir ficheiros `.blub` na IDE (a leitura já existe na DSL) e guardar/retomar sessões            | A |
| Executar o treino num ambiente isolado (*sandbox*) e mostrar métricas e gráficos na própria IDE    | A |
| Gráficos de exploração dos dados (histogramas, correlações)                                        | M |
| Mais explicações e quizzes, modo "explicar este resultado"                                         | M |
| Internacionalização (PT, EN, ...)                                                                  | M |
| Acessibilidade (navegação por teclado, leitores de ecrã, contraste) e avaliação com usuários reais | A |
| Suporte a Excel (`.xlsx`) além de CSV                                                              | M |
| Versão desktop ou *app* empacotada                                                                 | B |

### Qualidade e operações

| Ideia                                                                | Prioridade |
|----------------------------------------------------------------------|------------|
| Testes automáticos (`pytest`) e integração contínua (GitHub Actions) | M          |
| Testes de interface de ponta a ponta (Playwright)                    | M          |
| Empacotar a DSL como pacote Python instalável                        | M          |
| Dockerfile e *deploy* (gunicorn)                                     | M          |
| Registo de erros e métricas de utilização (com privacidade)          | B          |
| Modularizar blub.py                                                  | A          |
| Modularizar IDE                                                      | A          | 


---

## 15. Autoria, contribuições e licença

- **Autoria:** Gabrieli Machado Bianchin (Universidade Politécnica de Bragança), no âmbito da unidade curricular *Advanced Programming Technologies*.
- **Como contribuir:** **`[A COMPLETAR]`** (ver [§12](#12-fluxo-de-trabalho-com-git)).
- **Contacto:** **`[A COMPLETAR]`**
- **Licença:** **`[A COMPLETAR]`** (por exemplo MIT, se pretender permitir reutilização livre).
