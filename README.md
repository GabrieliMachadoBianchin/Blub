# Blub

**Blub** é uma IDE *low-code* para aprendizagem automática (machine learning) pensada para quem **não sabe programar**. O usuário clica em botões e escolhe opções, o Blub valida as escolhas, explica o que cada uma significa e gera o código Python (`.py`) e um notebook do Google Colab (`.ipynb`) prontos a executar.

O nome Blub designa duas coisas que trabalham juntas:

| Parte | O que é                                                                                                                                                                                                      | Pasta |
|---|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---|
| **DSL Blub** | Uma pequena linguagem declarativa que descreve um *pipeline* de machine learning (dados, pré-processamento, modelo, treino, avaliação, exportação). Tem parser, analisador semântico e tradutor para Python. | [`DSL/`](DSL/) |
| **IDE Blub** | Uma aplicação web (Flask) onde o usuário só clica. Cada clique constrói um programa Blub, que é validado e traduzido pela DSL.                                                                               | [`IDE/`](IDE/) |

> Projeto desenvolvido na unidade curricular *Advanced Programming Technologies* (UPB-20262027).

---

## Índice

1. [Contexto e objetivos](#contexto-e-objetivos)
2. [Funcionalidades](#funcionalidades)
3. [Requisitos e instalação](#requisitos-e-instalação)
4. [Início rápido: rodar o exemplo](#início-rápido-rodar-o-exemplo)
5. [Usar a IDE web, passo a passo](#usar-a-ide-web-passo-a-passo)
6. [A linguagem Blub](#a-linguagem-blub)
7. [Como funciona o `blub.py`](#como-funciona-o-blubpy)
8. [Estrutura do repositório](#estrutura-do-repositório)
9. [Limitações conhecidas](#limitações-conhecidas)
10. [Trabalhos futuros](#trabalhos-futuros)
11. [Documentação para quem quer desenvolver](#documentação-para-quem-quer-desenvolver)

---

## Contexto e objetivos

A aprendizagem automática é usada em cada vez mais áreas (saúde, economia, educação, ciências sociais), mas quem quer experimentá-la esbarra em duas barreiras:

1. **Programar.** As ferramentas habituais (Python, scikit-learn, Keras) exigem escrever código.
2. **Escolher bem.** Mesmo com ferramentas visuais, é fácil aplicar um algoritmo inadequado aos dados (por exemplo, usar KNN sem normalizar as variáveis, ou regressão linear para prever categorias) e interpretar mal o resultado. É o uso "às cegas" dos algoritmos.

O Blub ataca as duas barreiras:

- **Sem programar.** Tudo se faz por cliques numa interface web, organizada em etapas.
- **Aprender antes de usar.** A primeira etapa explica os conceitos essenciais (treino/teste, normalização, valores em falta, *overfitting*) e cada algoritmo (o que faz, quando usar, que cuidados ter), e tem um pequeno quiz.
- **Compatibilidade visível.** Depois de carregar o *dataset* e escolher a tarefa, cada algoritmo aparece com um indicador: verde (compatível), amarelo (precisa de atenção) ou vermelho (não serve). Os avisos explicam o porquê e sugerem a correção.
- **Código.** O resultado é um script Python e um notebook do Colab com explicações em cada passo, que o usuário pode ler, executar e, mais tarde, modificar. É também uma ponte para a programação tradicional.

### Para quem é

Estudantes, investigadores e profissionais de outras áreas que querem experimentar machine learning em dados em formato de tabela (CSV), e docentes que queiram uma ferramenta de apoio ao ensino.

### O que o Blub não é

- Não treina os modelos dentro da IDE: **gera o código**, que se executa no computador ou no Colab.
- Não substitui o estudo de estatística nem o juízo crítico sobre os dados. Os avisos ajudam, mas não garantem um bom modelo.

---

## Funcionalidades

- Assistente web em 6 etapas: **Aprender → Dados → Pré-processamento → Modelo → Treino e avaliação → Exportar**.
- Perfil automático do CSV (tipo de cada coluna, valores em falta, valores diferentes, pré-visualização).
- 8 algoritmos: regressão linear, regressão logística, árvore de decisão, Random Forest, KNN, SVM, K-means e rede neural (camadas configuráveis).
- Pré-processamento: tratar valores em falta (média, mediana, moda ou remover linhas), converter texto em números, normalizar e dividir treino/teste.
- Métricas: *accuracy*, precisão, *recall*, F1,
- Validação em tempo real (erros, avisos e dicas) com a linha do programa e uma sugestão de correção.
- Exportação para **Python** (`.py`), **Google Colab** (`.ipynb`) e **projeto Blub** (`.blub`).
- Tema claro e escuro, e aparência configurável num único ficheiro CSS.
- A mesma DSL pode ser usada **sem a IDE**, na linha de comandos.

---

## Requisitos e instalação

- **Python 3.9 ou superior**
- Um navegador moderno (para a IDE)

```bash
git clone https://github.com/GabrieliMachadoBianchin/Blub
cd Blub

# (recomendado) ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# para a IDE (inclui o Lark, que a DSL usa)
pip install -r IDE/requirements.txt

# apenas para a DSL na linha de comandos
pip install lark
```

Para **executar** o código que o Blub gera (no seu computador) precisa também de:

```bash
pip install pandas scikit-learn
pip install tensorflow           # só se usar redes neurais
```

No Google Colab estas bibliotecas já estão instaladas.

---

## Início rápido: rodar o exemplo

O repositório inclui um exemplo completo em [`DSL/examples/`](DSL/examples/): o *dataset* Iris, um programa Blub que o usa e os ficheiros gerados.

```bash
cd DSL
python blub.py examples/iris.blub
```

Saída esperada:

```
Gerado: examples/iris.py
Gerado: examples/iris.ipynb
```

O programa de entrada, [`examples/iris.blub`](DSL/examples/iris.blub), é:

```
dataset iris from "iris.csv" {
  target: species
  task: classification
}

preprocess {
  fill_missing numeric with mean
  normalize numeric
  split train 0.8 test 0.2 seed 42
}

model rf = random_forest {
  trees: 100
  max_depth: 5
}

model vizinhos = knn {
  k: 5
}

train rf
train vizinhos
evaluate rf with accuracy, f1
evaluate vizinhos with accuracy, f1

export python "iris.py"
export colab "iris.ipynb"
```

Para executar o script gerado:

```bash
cd examples
python iris.py
```

```
(150, 5)
[rf] accuracy: 1.0000
[rf] f1: 1.0000
[vizinhos] accuracy: 1.0000
[vizinhos] f1: 1.0000
```

### Opções da linha de comandos

```bash
python blub.py programa.blub                # valida e gera os ficheiros dos "export"
python blub.py programa.blub --check        # só valida, não gera nada
python blub.py programa.blub --out saida    # escolhe a pasta de saída
```

Se o CSV existir junto do programa, o Blub analisa-o e faz também as validações sobre os dados. Se não existir, avisa que essas validações foram ignoradas. O código de saída é `1` quando há erros (útil em *scripts*).

### Exemplos de erros

Erro semântico (algoritmo incompatível com a tarefa):

```
ruim.blub:5: error: Regressão linear não serve para classificação.
    Para esta tarefa, experimente: Regressão logística, Árvore de decisão, Random Forest, ...
```

Erro de sintaxe (falta o `:`):

```
sintaxe.blub:2: error: Coluna 10: encontrei 'species', mas esperava ':'.
      target species
             ^
```

---

## Usar a IDE web, passo a passo

### Subir

```bash
cd IDE
pip install -r requirements.txt
python app.py
```

Abra **http://127.0.0.1:5000** no navegador. Para parar, use `Ctrl+C` no terminal.

### O ecrã

- **Coluna da esquerda:** as 6 etapas. Pode saltar entre elas a qualquer momento; as etapas concluídas ficam assinaladas com ✓.
- **Centro:** o conteúdo da etapa atual.
- **Coluna da direita:**
  - **Avisos**: a validação em tempo real. Erros (bloqueiam a exportação), avisos e dicas, com a linha do programa e uma sugestão.
  - **Ver programa Blub**: o programa gerado pelos seus cliques, só de leitura.
- **Botão no topo:** alterna entre tema claro e escuro.

### Etapa 1: Aprender

Leia os conceitos (treino/teste, normalização, valores em falta, *overfitting*), abra cada algoritmo para ver *o que faz*, *quando usar* e *cuidados*, e responda ao quiz. Não é obrigatório, mas é a razão de ser do Blub.

### Etapa 2: Dados

1. Clique em **Carregar CSV** e escolha o seu ficheiro, ou em **Usar exemplo Iris** para experimentar. (O ficheiro não é guardado no servidor.)
2. Veja o perfil: número de linhas e colunas, o tipo de cada coluna (Número ou Texto), os valores em falta e as primeiras linhas.
3. Escolha **o que quer fazer**:
   - *Classificação*: prever uma categoria.
   - *Regressão*: prever um número.
   - *Agrupamento*: encontrar grupos sem categorias conhecidas.

   O Blub sugere uma tarefa com base na última coluna; confirme ou altere.
4. Em classificação e regressão, escolha a **coluna a prever (alvo)**.
5. (Opcional) Abra **Variáveis de entrada** para desmarcar colunas que não devem ser usadas (por exemplo, identificadores).

### Etapa 3: Pré-processamento

- **Valores em falta:** escolha como tratar (média, mediana, valor mais frequente ou remover as linhas incompletas).
- **Texto em números:** marque *Converter categorias em números* se houver colunas de texto. Os algoritmos só aceitam números.
- **Normalização:** marque se for usar KNN, SVM, K-means ou redes neurais (o Blub avisa quando falta).
- **Treino e teste:** ajuste a percentagem de dados reservada para o treino e a semente aleatória (com a mesma semente, os resultados repetem-se).

As opções vêm pré-preenchidas com sugestões baseadas nos seus dados.

### Etapa 4: Modelo

1. Cada algoritmo aparece como um cartão com um ponto: **verde** (compatível), **amarelo** (precisa de atenção, por exemplo exige normalização) ou **vermelho** (não serve para a tarefa; fica desativado). Leia os motivos no cartão.
2. Clique num cartão para **adicionar** o modelo. Pode adicionar vários, para os comparar.
3. Em **Modelos escolhidos**, ajuste o nome e os parâmetros (cada um tem uma explicação). Nas **redes neurais**, use *Adicionar camada* e *Remover* para definir as camadas e as ativações.

### Etapa 5: Treino e avaliação

Escolha quais os modelos a treinar e que **métricas** usar (só aparecem as que fazem sentido para a sua tarefa; cada uma tem uma explicação).

### Etapa 6: Exportar

Com o programa válido (sem erros), os botões ficam ativos:

| Botão | Resultado |
|---|---|
| **Baixar .py** | Script Python. Coloque-o junto do CSV e execute `python nome.py`. |
| **Baixar notebook (.ipynb)** | Notebook com explicações em cada passo. No Colab: *Ficheiro → Carregar notebook*, execute as células por ordem e carregue o CSV quando a primeira célula pedir. |
| **Baixar .blub** | O programa Blub gerado, para guardar ou usar na linha de comandos. |

---

## A linguagem Blub

Um programa Blub é uma sequência de declarações. Não tem ciclos nem condicionais: descreve **o quê**, não **como**. Na IDE o usuário nunca a escreve (cada clique gera uma instrução), mas pode escrevê-la à mão e usá-la na linha de comandos.

| Declaração | Para que serve | Exemplo |
|---|---|---|
| `dataset` | Ficheiro CSV, coluna alvo, tarefa e (opcional) variáveis de entrada | `dataset iris from "iris.csv" { target: species  task: classification }` |
| `preprocess` | Passos de preparação dos dados | `fill_missing numeric with mean`, `normalize numeric`, `encode categorical`, `split train 0.8 test 0.2 seed 42` |
| `model` | Algoritmo e parâmetros | `model rf = random_forest { trees: 100 }` |
| `train` | Treinar um modelo | `train rf` |
| `evaluate` | Métricas num modelo treinado | `evaluate rf with accuracy, f1` |
| `export` | Ficheiros de saída | `export python "iris.py"`, `export colab "iris.ipynb"` |

**Algoritmos e parâmetros**

| Algoritmo | Tarefas | Parâmetros |
|---|---|---|
| `linear_regression` | regressão | (nenhum) |
| `logistic_regression` | classificação | `c`, `max_iter` |
| `decision_tree` | classificação, regressão | `max_depth` |
| `random_forest` | classificação, regressão | `trees`, `max_depth` |
| `knn` | classificação, regressão | `k` |
| `svm` | classificação | `kernel`, `c` |
| `kmeans` | agrupamento | `k` |
| `neural_network` | classificação, regressão | `epochs`, `learning_rate`, `batch_size` e camadas `layer dense N activation relu` |

**Métricas:** `accuracy`, `precision`, `recall`, `f1` (classificação); `mse`, `rmse`, `r2` (regressão); `silhouette` (agrupamento).

Nomes de colunas com espaços ou acentos escrevem-se entre aspas (`target: "Sepal Length"`). Comentários começam com `#`.

A gramática formal (Lark) está em [`DSL/blub.lark`](DSL/blub.lark).

---

## Como funciona o `blub.py`

[`DSL/blub.py`](DSL/blub.py) é o coração do projeto. É usado **tanto pela linha de comandos como pela IDE**, o que garante que ambas geram exatamente o mesmo código. Está organizado em secções, na ordem em que o programa é processado.

### Visão geral: o que chama o quê

```
texto Blub
   │
   ▼
parse(source)                                  (1) análise sintática
   ├─ PARSER.parse(source)       Lark (LALR) + blub.lark  →  árvore (Tree)
   │    └─ erro?  _syntax_error() → BlubSyntaxError (linha, coluna, contexto)
   └─ ToAST().transform(tree)    Transformer              →  Program (AST)
   │
   ▼
analyze(program, profile, KB)                  (2) análise semântica
   └─ lista de Diagnostic (error / warning / info)
   │        ├─ usa o perfil do CSV (profile_csv / profile_csv_text)
   │        └─ usa a base de conhecimento (knowledge.json)
   │
   ▼  só se não houver erros
generate(program, KB)                          (3) geração de código
   └─ CodeGen.generate()  → gen_dataset / gen_preprocess / gen_model /
   │                         gen_train / gen_evaluate / gen_export
   ▼
Bundle (imports + blocos de código + exports)
   ├─ to_python(bundle)     →  script .py
   └─ to_notebook(bundle)   →  notebook .ipynb
```

A função `translate(source, profile)` encadeia estes três passos e devolve um objeto `Result` (`ok`, `diagnostics`, `python`, `notebook`, `exports`). É a **única função** de que a IDE e a CLI precisam para traduzir um programa.

### Secção a secção

**1. AST (dataclasses).** `Dataset`, `Preprocess` (com `FillMissing`, `Normalize`, `Encode`, `Split`), `Model` (com `Setting` e `Layer`), `Train`, `Evaluate`, `Export` e `Program`. Cada nó guarda a `line` do texto de origem, usada nas mensagens de erro.

**2. Ações semânticas (`ToAST`).** Uma subclasse de `Transformer` do Lark, com **um método por regra** da gramática (ou por *alias* definido com `->`, como `scope_all` e `scope_column`). O Lark percorre a árvore de baixo para cima e cada método converte os filhos num nó da AST. O decorador `@v_args(inline=True, meta=True)` entrega ao método a linha (`meta.line`) e os filhos como argumentos.

**3. Erros de sintaxe.** O Lark lança `UnexpectedInput`. `_syntax_error()` converte-o em `BlubSyntaxError` com mensagem em português ("encontrei X, mas esperava Y"), linha, coluna e o excerto do código com um `^` a apontar para o erro. Os nomes técnicos dos *tokens* são traduzidos por `_friendly()`.

**4. Perfil do dataset.** `profile_csv_text()` / `profile_csv()` lêem o CSV e calculam, por coluna, o tipo (`numeric` ou `categorical`), os valores em falta e os valores diferentes, além do número de linhas e de uma pré-visualização. É o que permite validar a compatibilidade com os dados.

**5. Analisador semântico (`analyze`).** Percorre a AST e devolve uma lista de `Diagnostic`. Verifica, entre outras coisas:
  - estrutura do programa (um só `dataset`, o primeiro; um só `preprocess`; um só `split`);
  - dataset: tarefa e alvo existentes e coerentes com o tipo da coluna;
  - pré-processamento: colunas existentes e numéricas; divisão treino/teste que soma 1;
  - modelos: algoritmo compatível com a tarefa, parâmetros válidos (tipo, intervalo, escolhas), camadas da rede neural coerentes com o número de classes;
  - dados: valores em falta sem tratamento, categorias sem `encode`, falta de normalização, poucos exemplos;
  - ordem: `train` antes de `evaluate`, métricas compatíveis com a tarefa, extensões dos `export`.

  As regras específicas de cada algoritmo vêm de [`knowledge.json`](DSL/knowledge.json), não estão no código.

**6. Compatibilidade para os cartões (`algorithm_compatibility`).** Devolve, para cada algoritmo, o nível (`green`/`yellow`/`red`) e os motivos. É o que a IDE usa na etapa Modelo.

**7. Gerador de código (`CodeGen`).** Percorre a AST na ordem do programa e, para cada declaração, chama o método `gen_<tipo>` correspondente. Cada método acrescenta um `Block` (título, explicação e código) e regista os `import` necessários. Pontos importantes:
  - o pré-processamento segue sempre a ordem: remover linhas → converter categorias → dividir treino/teste → preencher e normalizar. Assim, as médias e a normalização são calculadas **só com o treino**, evitando fuga de informação para o teste;
  - sem bloco `preprocess`, `ensure_split()` aplica uma divisão 80/20 com semente 42;
  - as sementes aleatórias são fixas, para os resultados serem reproduzíveis.

**8. Saídas.** `to_python()` junta os imports e os blocos num script com cabeçalhos. `to_notebook()` cria um notebook (nbformat 4), com uma célula de texto e uma de código por bloco e uma primeira célula que pede o CSV no Colab.

**9. Construtor de programa (`project_to_source`).** Converte o estado da IDE (um `dict`/JSON com as escolhas do usuário) em texto Blub bem formado. É a ponte entre os cliques e a DSL.

**10. Linha de comandos (`main`).** Lê o ficheiro, faz um `parse` rápido para descobrir o caminho do CSV, calcula o perfil se o ficheiro existir, chama `translate()`, imprime os diagnósticos e escreve os ficheiros dos `export`.

### E na IDE?

```
clique no navegador
   → atualiza o objeto `state` (static/js/app.js)
   → project() cria o JSON do projeto
   → POST /api/compile                                  (IDE/app.py)
        → project_to_source()   JSON → texto Blub
        → translate()           parse → analyze → generate
   → resposta JSON: programa, diagnósticos, python, notebook
   → updateLive() mostra Avisos e o programa, e ativa os botões de exportar
```

Os detalhes (rotas, formato do JSON, como estender) estão no [`DEVELOPMENT-GUIDE.md`](DEVELOPMENT-GUIDE.md).

---

## Estrutura do repositório

```
Blub/
├── README.md
├── DEVELOPMENT-GUIDE.md
├── DSL/
│   ├── blub.lark            gramática (Lark)
│   ├── blub.py              parser, analisador semântico, tradutor e CLI
│   ├── knowledge.json       base de conhecimento (algoritmos, métricas, conceitos, quiz)
│   └── examples/
│       ├── iris.csv         dataset de exemplo
│       ├── iris.blub        programa de entrada
│       ├── iris.py          saída gerada (Python)
│       └── iris.ipynb       saída gerada (Colab)
└── IDE/
    ├── app.py               servidor Flask (rotas da API)
    ├── config.py            
    ├── requirements.txt
    ├── templates/index.html
    └── static/
        ├── css/theme.css    aparência (variáveis)
        ├── css/style.css    estrutura
        └── js/app.js        lógica da interface
```

---

## Limitações conhecidas

- O Blub **gera** o código mas não o executa: o treino faz-se no computador do usuário ou no Colab.
- A IDE **exporta** ficheiros `.blub`, mas ainda não os reabre (a leitura está disponível na linha de comandos).
- Um *dataset*, um bloco `preprocess` e uma divisão treino/teste por programa.
- A normalização usa `StandardScaler` (média 0, desvio-padrão 1), calculado só com o treino.
- `fill_missing` só trata colunas numéricas; as categorias tratam-se com `encode categorical`.
- Só dados em tabela (CSV). Não há suporte para imagens, texto ou séries temporais.
- As fontes vêm do Google Fonts; sem internet usam-se fontes de reserva.

---

## Trabalhos futuros

Algumas direções planeadas (a lista completa, com prioridades, está no [`DEVELOPMENT-GUIDE.md`](DEVELOPMENT-GUIDE.md#roadmap-e-trabalhos-futuros)):

- Reabrir ficheiros `.blub` na IDE e guardar sessões.
- Executar o treino num ambiente isolado e mostrar métricas e gráficos na própria IDE.
- Mais algoritmos, validação cruzada, ajuste de hiperparâmetros e mais métricas (matriz de confusão, curva ROC).
- Testes automáticos e *deploy* (Docker).
- Internacionalização e melhorias de acessibilidade.
- Modularizar o código, tanto do blub.py quanto do frontend.
- Fazer diagramas para explicar o fluxo de ações (blub.py e web).

---

## Documentação para quem quer desenvolver

Consulte o [`DEVELOPMENT-GUIDE.md`](DEVELOPMENT-GUIDE.md): arquitetura, API, como adicionar algoritmos e métricas, testes, convenções e roadmap.

## Autoria e licença

Autoria: Gabrieli Machado Bianchin.
Licença: *[a definir]*.