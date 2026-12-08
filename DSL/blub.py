#!/usr/bin/env python3
"""
Blub - parser, analisador semântico e tradutor (Lark).

Pipeline completo:

    texto .blub --(Lark, LALR)--> árvore --(Transformer)--> AST
        --(analisador semântico + base de conhecimento)--> diagnósticos
        --(gerador de código)--> script .py  e  notebook .ipynb (Colab)

Uso em linha de comandos:

    python blub.py examples/iris.blub              # valida e gera os ficheiros
    python blub.py examples/iris.blub --check      # só valida
    python blub.py examples/iris.blub --out saida  # escolhe a pasta de saída

Este módulo é usado tanto pela linha de comandos como pela IDE (pasta IDE),
o que garante que ambas geram exatamente o mesmo código.
"""
from __future__ import annotations

import argparse
import builtins
import csv
import difflib
import io
import json
import keyword
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from lark import Lark, Transformer, v_args
from lark.exceptions import UnexpectedCharacters, UnexpectedInput, UnexpectedToken

HERE = Path(__file__).resolve().parent

# Base de conhecimento: algoritmos, parâmetros, métricas e textos pedagógicos.
KB: dict = json.loads((HERE / "knowledge.json").read_text(encoding="utf-8"))

# Parser LALR(1) gerado a partir da gramática. propagate_positions guarda a
# linha de cada regra, que depois é usada nas mensagens do analisador semântico.
PARSER = Lark.open(str(HERE / "blub.lark"), parser="lalr", propagate_positions=True)


# =============================================================================
# 1. AST (árvore sintática abstrata)
# =============================================================================
@dataclass
class Scope:
    kind: str                      # "all" | "numeric" | "column"
    name: Optional[str] = None     # nome da coluna quando kind == "column"


@dataclass
class Dataset:
    name: str
    path: str
    target: Optional[str] = None
    task: Optional[str] = None
    features: Optional[list] = None
    line: int = 0


@dataclass
class FillMissing:
    scope: Scope
    method: str
    line: int = 0


@dataclass
class Normalize:
    scope: Scope
    line: int = 0


@dataclass
class Encode:
    line: int = 0


@dataclass
class Split:
    train: float
    test: float
    seed: Optional[int] = None
    line: int = 0


@dataclass
class Preprocess:
    ops: list
    line: int = 0


@dataclass
class Setting:
    name: str
    value: object
    line: int = 0


@dataclass
class Layer:
    units: int
    activation: str
    line: int = 0


@dataclass
class Model:
    name: str
    algorithm: str
    settings: list = field(default_factory=list)
    layers: list = field(default_factory=list)
    line: int = 0


@dataclass
class Train:
    model: str
    line: int = 0


@dataclass
class Evaluate:
    model: str
    metrics: list
    line: int = 0


@dataclass
class Export:
    fmt: str
    path: str
    line: int = 0


@dataclass
class Program:
    statements: list


# =============================================================================
# 2. Ações semânticas do Lark: árvore -> AST
# =============================================================================
def _unquote(text: str) -> str:
    """Remove as aspas de um STRING do Lark (formato compatível com JSON)."""
    try:
        return json.loads(text)
    except ValueError:
        return text[1:-1]


def _value(tok):
    """Converte um token de valor (INT, FLOAT, STRING, BOOL) para Python."""
    if tok.type == "INT":
        return int(tok)
    if tok.type == "FLOAT":
        return float(tok)
    if tok.type == "STRING":
        return _unquote(str(tok))
    if tok.type == "BOOL":
        return str(tok) == "true"
    return str(tok)


def _col(tok) -> str:
    """Nome de coluna: identificador simples ou texto entre aspas."""
    return _unquote(str(tok)) if tok.type == "STRING" else str(tok)


@v_args(inline=True, meta=True)       # cada método recebe (meta, *filhos)
class ToAST(Transformer):
    """Um método por regra da gramática (ou por alias definido com '->')."""

    def start(self, meta, *stmts):
        return Program(list(stmts))

    # --- dados ---
    def dataset(self, meta, name, path, *props):
        ds = Dataset(str(name), _value(path), line=meta.line)
        for key, val in props:
            setattr(ds, key, val)
        return ds

    def target(self, meta, col):
        return ("target", _col(col))

    def task(self, meta, kind):
        return ("task", str(kind))

    def features(self, meta, *cols):
        return ("features", [_col(c) for c in cols])

    # --- pré-processamento ---
    def preprocess(self, meta, *ops):
        return Preprocess(list(ops), meta.line)

    def fill_missing(self, meta, scope, method):
        return FillMissing(scope, str(method), meta.line)

    def normalize(self, meta, scope):
        return Normalize(scope, meta.line)

    def encode(self, meta):
        return Encode(meta.line)

    def split(self, meta, train, test, seed=None):
        return Split(float(train), float(test), int(seed) if seed is not None else None, meta.line)

    def scope_all(self, meta):
        return Scope("all")

    def scope_numeric(self, meta):
        return Scope("numeric")

    def scope_column(self, meta, col):
        return Scope("column", _col(col))

    # --- modelo ---
    def model(self, meta, name, algorithm, *items):
        m = Model(str(name), str(algorithm), line=meta.line)
        for it in items:
            (m.layers if isinstance(it, Layer) else m.settings).append(it)
        return m

    def setting(self, meta, name, value):
        return Setting(str(name), _value(value), meta.line)

    def layer(self, meta, units, activation):
        return Layer(int(units), str(activation), meta.line)

    # --- treino, avaliação, exportação ---
    def train(self, meta, name):
        return Train(str(name), meta.line)

    def evaluate(self, meta, name, *metrics):
        return Evaluate(str(name), [str(m) for m in metrics], meta.line)

    def export(self, meta, fmt, path):
        return Export(str(fmt), _value(path), meta.line)


# =============================================================================
# 3. Erros de sintaxe com mensagens claras
# =============================================================================
class BlubSyntaxError(Exception):
    def __init__(self, message: str, line: int, column: int, context: str = ""):
        super().__init__(message)
        self.message, self.line, self.column, self.context = message, line, column, context


_TERM_NAMES = {
    "LBRACE": "'{'", "RBRACE": "'}'", "COLON": "':'", "COMMA": "','", "EQUAL": "'='",
    "LSQB": "'['", "RSQB": "']'", "$END": "o fim do programa", "ID": "um nome",
    "STRING": "um texto entre aspas", "INT": "um número inteiro",
    "FLOAT": "um número decimal (ex.: 0.8)",
    "TASK_TYPE": "uma tarefa (classification, regression ou clustering)",
    "ALGORITHM": "um algoritmo (ex.: random_forest)",
    "FILL_METHOD": "um método (mean, median, mode ou drop)",
    "ACTIVATION": "uma ativação (relu, sigmoid, tanh, softmax ou linear)",
    "METRIC": "uma métrica (ex.: accuracy)", "EXPORT_FMT": "python ou colab",
    "BOOL": "true ou false",
}
_STATEMENT_START = {"DATASET", "PREPROCESS", "MODEL", "TRAIN", "EVALUATE", "EXPORT"}


def _friendly(term: str) -> str:
    return _TERM_NAMES.get(term) or f"'{term.lower()}'"


def _syntax_error(exc: UnexpectedInput, source: str) -> BlubSyntaxError:
    line, col = getattr(exc, "line", 1) or 1, getattr(exc, "column", 1) or 1
    try:
        context = exc.get_context(source).rstrip()
    except Exception:
        context = ""
    if isinstance(exc, UnexpectedToken):
        found = "o fim do programa" if exc.token.type == "$END" else f"'{exc.token}'"
        expected = set(exc.expected)
        if _STATEMENT_START <= expected:
            wanted = "o início de uma declaração (dataset, preprocess, model, train, evaluate ou export)"
        else:
            wanted = " ou ".join(sorted(_friendly(t) for t in expected))
        msg = f"encontrei {found}, mas esperava {wanted}."
    elif isinstance(exc, UnexpectedCharacters):
        msg = f"caractere inesperado '{exc.char}'."
    else:
        msg = "o programa está incompleto."
    return BlubSyntaxError(msg, line, col, context)


def parse(source: str) -> Program:
    """Analisa o texto e devolve a AST; lança BlubSyntaxError se houver erro."""
    try:
        tree = PARSER.parse(source)
    except UnexpectedInput as exc:
        raise _syntax_error(exc, source) from None
    return ToAST().transform(tree)


# =============================================================================
# 4. Perfil do dataset (usado nas validações de compatibilidade)
# =============================================================================
_MISSING = {"", "na", "nan", "null", "none", "n/a"}


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def profile_csv_text(text: str, preview_rows: int = 5) -> dict:
    """Perfil de um CSV: nº de linhas e, por coluna, tipo, valores em falta e únicos."""
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    header = next(reader, [])
    header = [h.strip() for h in header]
    stats = {h: {"missing": 0, "numeric": True, "values": set()} for h in header}
    n_rows, preview = 0, []
    for row in reader:
        if not any(cell.strip() for cell in row):
            continue
        n_rows += 1
        if len(preview) < preview_rows:
            preview.append(row)
        for h, cell in zip(header, row):
            cell = cell.strip()
            st = stats[h]
            if cell.lower() in _MISSING:
                st["missing"] += 1
                continue
            st["values"].add(cell)
            if st["numeric"] and not _is_number(cell):
                st["numeric"] = False
    columns = {
        h: {"dtype": "numeric" if st["numeric"] and st["values"] else "categorical",
            "missing": st["missing"], "unique": len(st["values"])}
        for h, st in stats.items()
    }
    return {"n_rows": n_rows, "columns": columns, "preview": {"columns": header, "rows": preview}}


def profile_csv(path) -> dict:
    prof = profile_csv_text(Path(path).read_text(encoding="utf-8-sig"))
    prof["path"] = Path(path).name
    return prof


# =============================================================================
# 5. Analisador semântico
# =============================================================================
@dataclass
class Diagnostic:
    level: str                     # "error" | "warning" | "info"
    message: str
    line: Optional[int] = None
    hint: Optional[str] = None

    def to_dict(self) -> dict:
        return {"level": self.level, "message": self.message, "line": self.line, "hint": self.hint}


# Nomes que o código gerado já usa; um modelo com estes nomes causaria conflitos.
RESERVED_NAMES = {
    "df", "X", "y", "np", "pd", "keras", "target", "features", "cols", "mask", "scaler",
    "to_float", "fill_values", "label_encoder", "X_train", "X_test", "y_train", "y_test",
    "y_train_enc", "y_test_enc", "train_test_split", "StandardScaler", "LabelEncoder",
}


def _suggest(word: str, options) -> str:
    close = difflib.get_close_matches(word, list(options), n=1)
    return f"Quis dizer '{close[0]}'?" if close else "Opções: " + ", ".join(sorted(options))


def _feature_cols(ds: Dataset, profile: Optional[dict]):
    if ds.features:
        return list(ds.features)
    if profile:
        return [c for c in profile["columns"] if c != ds.target]
    return None


def analyze(program: Program, profile: Optional[dict] = None, kb: dict = KB) -> list:
    """Valida o programa. Devolve uma lista de Diagnostic (erros, avisos e dicas)."""
    diags: list = []

    def err(msg, line, hint=None):
        diags.append(Diagnostic("error", msg, line, hint))

    def warn(msg, line, hint=None):
        diags.append(Diagnostic("warning", msg, line, hint))

    def info(msg, line, hint=None):
        diags.append(Diagnostic("info", msg, line, hint))

    cols = profile["columns"] if profile else None
    n_rows = profile["n_rows"] if profile else None
    stmts = program.statements
    datasets = [s for s in stmts if isinstance(s, Dataset)]
    preps = [s for s in stmts if isinstance(s, Preprocess)]
    ops = [op for p in preps for op in p.ops]
    ds: Optional[Dataset] = datasets[0] if datasets else None

    # ---- estrutura geral -------------------------------------------------
    if not datasets:
        err("O programa não declara nenhum dataset.", 1, "Comece com: dataset nome from \"ficheiro.csv\" { ... }")
    for extra in datasets[1:]:
        err("Só é permitido um dataset por programa.", extra.line)
    if stmts and ds and stmts[0] is not ds:
        err("O dataset tem de ser a primeira declaração.", stmts[0].line)
    if len(preps) > 1:
        err("Só é permitido um bloco preprocess.", preps[1].line, "Junte todos os passos num único bloco.")
    if len([o for o in ops if isinstance(o, Split)]) > 1:
        err("O programa tem mais do que uma divisão treino/teste (split).", [o for o in ops if isinstance(o, Split)][1].line)

    task = ds.task if ds else None
    feats = _feature_cols(ds, profile) if ds else None

    # ---- dataset ---------------------------------------------------------
    if ds:
        if not task:
            err("Falta indicar a tarefa do dataset.", ds.line, "Acrescente: task: classification (ou regression, clustering).")
        if task == "clustering" and ds.target:
            warn("O agrupamento não usa coluna alvo; 'target' será ignorado.", ds.line)
        if task in ("classification", "regression") and not ds.target:
            err("Falta indicar a coluna alvo (o que quer prever).", ds.line, "Acrescente: target: nome_da_coluna")
        if cols is not None:
            if ds.target and task != "clustering" and ds.target not in cols:
                err(f"A coluna alvo '{ds.target}' não existe no dataset.", ds.line, _suggest(ds.target, cols))
            for f in ds.features or []:
                if f not in cols:
                    err(f"A coluna '{f}' não existe no dataset.", ds.line, _suggest(f, cols))
            if ds.target and ds.target in (ds.features or []):
                err("A coluna alvo não pode ser também uma variável de entrada.", ds.line)
            tcol = cols.get(ds.target) if ds.target else None
            if tcol and task == "regression" and tcol["dtype"] != "numeric":
                err(f"A regressão prevê números, mas '{ds.target}' contém texto/categorias.", ds.line,
                    "Use task: classification, ou escolha outra coluna alvo.")
            if tcol and task == "classification" and tcol["dtype"] == "numeric" and tcol["unique"] > 20:
                warn(f"'{ds.target}' é numérica com {tcol['unique']} valores diferentes; talvez o problema seja de regressão.", ds.line)
            if tcol and tcol["missing"] and task != "clustering":
                info(f"A coluna alvo tem {tcol['missing']} valores em falta; essas linhas serão removidas.", ds.line)

    # ---- pré-processamento ----------------------------------------------
    for op in ops:
        scope = getattr(op, "scope", None)
        if scope and scope.kind == "column" and cols is not None:
            if scope.name not in cols:
                err(f"A coluna '{scope.name}' não existe no dataset.", op.line, _suggest(scope.name, cols))
            elif cols[scope.name]["dtype"] != "numeric":
                err(f"'{scope.name}' é uma coluna de texto; este passo só funciona com colunas numéricas.", op.line,
                    "Use 'encode categorical' para converter categorias em números.")
        if isinstance(op, Split):
            if not (0 < op.train < 1 and 0 < op.test < 1) or abs(op.train + op.test - 1) > 1e-9:
                err("Na divisão treino/teste os dois valores têm de estar entre 0 e 1 e somar 1.", op.line,
                    "Por exemplo: split train 0.8 test 0.2")
            elif task == "clustering":
                warn("O agrupamento não usa divisão treino/teste; o split será ignorado.", op.line)
    has_split = any(isinstance(o, Split) for o in ops)
    has_encode = any(isinstance(o, Encode) for o in ops)
    has_norm = any(isinstance(o, Normalize) and o.scope.kind in ("all", "numeric") for o in ops)

    # colunas cujo problema (valores em falta) está tratado
    covered, dropped_all = set(), False
    for op in ops:
        if isinstance(op, FillMissing) and cols is not None:
            if op.scope.kind == "column":
                covered.add(op.scope.name)
            else:
                covered |= {c for c in (feats or []) if cols[c]["dtype"] == "numeric"}
            if op.method == "drop":
                dropped_all = dropped_all or op.scope.kind == "all"
                if op.scope.kind == "all":
                    covered |= set(feats or [])
    if has_encode and cols is not None:
        covered |= {c for c in (feats or []) if cols[c]["dtype"] == "categorical"}

    # ---- modelos / treino / avaliação -------------------------------------
    models: dict = {}
    trained: set = set()
    first_model_checked = False
    for st in stmts:
        if ds and st is not ds and isinstance(st, Preprocess) and models:
            err("O bloco preprocess tem de vir antes dos modelos.", st.line)

        if isinstance(st, Model):
            algo = kb["algorithms"][st.algorithm]
            if st.name in models:
                err(f"Já existe um modelo chamado '{st.name}'.", st.line)
            if st.name in RESERVED_NAMES or keyword.iskeyword(st.name) or hasattr(builtins, st.name):
                err(f"'{st.name}' é um nome reservado.", st.line, "Escolha outro nome para o modelo (ex.: modelo1).")
            models[st.name] = st

            if task and task not in algo["tasks"]:
                valid = [a["label"] for a in kb["algorithms"].values() if task in a["tasks"]]
                err(f"{algo['label']} não serve para {kb['tasks'][task]['label'].lower()}.", st.line,
                    "Para esta tarefa, experimente: " + ", ".join(valid) + ".")

            # parâmetros
            seen = set()
            for s in st.settings:
                spec = algo["params"].get(s.name)
                if s.name in seen:
                    err(f"O parâmetro '{s.name}' está repetido.", s.line)
                seen.add(s.name)
                if not spec:
                    valid = list(algo["params"])
                    err(f"'{s.name}' não é um parâmetro de {algo['label']}.", s.line,
                        _suggest(s.name, valid) if valid else "Este algoritmo não tem parâmetros.")
                    continue
                v, t = s.value, spec["type"]
                ok = (t == "int" and isinstance(v, int) and not isinstance(v, bool)) or \
                     (t == "float" and isinstance(v, (int, float)) and not isinstance(v, bool)) or \
                     (t == "string" and isinstance(v, str))
                if not ok:
                    err(f"'{s.name}' deve ser {'um texto entre aspas' if t == 'string' else 'um número' + (' inteiro' if t == 'int' else '')}.", s.line)
                elif t == "string" and v not in spec.get("choices", [v]):
                    err(f"Valor inválido para '{s.name}'.", s.line, "Valores possíveis: " + ", ".join(spec["choices"]))
                elif t != "string" and not (spec["min"] <= v <= spec["max"]):
                    err(f"'{s.name}' deve estar entre {spec['min']} e {spec['max']}.", s.line)

            # redes neurais
            if st.algorithm == "neural_network":
                if not st.layers:
                    err("A rede neural precisa de pelo menos uma camada.", st.line, "Acrescente: layer dense 16 activation relu")
                for ly in st.layers:
                    if ly.units < 1:
                        err("Uma camada precisa de pelo menos 1 unidade.", ly.line)
                if st.layers:
                    last = st.layers[-1]
                    tcol = cols.get(ds.target) if (cols and ds and ds.target) else None
                    if task == "regression":
                        if last.units != 1:
                            err("Na regressão a última camada deve ter 1 unidade.", last.line)
                        elif last.activation != "linear":
                            warn("Na regressão a última camada costuma usar a ativação 'linear'.", last.line)
                    elif task == "classification":
                        k = tcol["unique"] if tcol else None
                        if k and k > 2 and not (last.units == k and last.activation == "softmax"):
                            err(f"Com {k} classes, a última camada deve ter {k} unidades e ativação softmax.", last.line)
                        elif k == 2 and not (last.units == 1 and last.activation == "sigmoid") and \
                                not (last.units == 2 and last.activation == "softmax"):
                            err("Com 2 classes, use 1 unidade com sigmoid (ou 2 com softmax).", last.line)
                        elif not k and last.activation not in ("softmax", "sigmoid"):
                            warn("Na classificação a última camada costuma usar softmax ou sigmoid.", last.line)
            elif st.layers:
                err("Só as redes neurais têm camadas (layer).", st.layers[0].line)

            # compatibilidade com os dados
            if not first_model_checked and cols is not None and feats is not None:
                first_model_checked = True
                miss = [c for c in feats if cols[c]["missing"] and c not in covered]
                if miss:
                    err("Há colunas com valores em falta que nenhum passo trata: " + ", ".join(miss) + ".", st.line,
                        "No bloco preprocess acrescente, por exemplo: fill_missing numeric with mean")
                cats = [c for c in feats if cols[c]["dtype"] == "categorical"]
                if cats and not has_encode:
                    err("Há colunas de texto (categorias): " + ", ".join(cats) + ". Os algoritmos só aceitam números.", st.line,
                        "No bloco preprocess acrescente: encode categorical")
            if algo["scaling"] == "required" and not has_norm:
                warn(f"{algo['label']} usa distâncias e exige variáveis normalizadas.", st.line,
                     "No bloco preprocess acrescente: normalize numeric")
            elif algo["scaling"] == "recommended" and not has_norm:
                info(f"{algo['label']} costuma funcionar melhor com variáveis normalizadas.", st.line,
                     "No bloco preprocess acrescente: normalize numeric")
            if n_rows is not None and n_rows < algo["min_rows"]:
                warn(f"{algo['label']} costuma precisar de mais exemplos (o dataset tem {n_rows}; recomendado: {algo['min_rows']}+).", st.line)
            if not preps and task in ("classification", "regression") and not has_split:
                info("Sem bloco preprocess: será usada a divisão 80% treino / 20% teste (seed 42).", st.line)

        elif isinstance(st, Train):
            if st.model not in models:
                err(f"O modelo '{st.model}' não foi declarado.", st.line, _suggest(st.model, models) if models else "Declare-o antes com 'model'.")
            else:
                if st.model in trained:
                    warn(f"O modelo '{st.model}' já foi treinado.", st.line)
                trained.add(st.model)

        elif isinstance(st, Evaluate):
            if st.model not in models:
                err(f"O modelo '{st.model}' não foi declarado.", st.line, _suggest(st.model, models) if models else None)
            elif st.model not in trained:
                err(f"O modelo '{st.model}' tem de ser treinado antes de ser avaliado.", st.line, f"Acrescente antes: train {st.model}")
            for m in st.metrics:
                if task and task not in kb["metrics"][m]["tasks"]:
                    valid = [k for k, v in kb["metrics"].items() if task in v["tasks"]]
                    err(f"A métrica '{m}' não se aplica a {kb['tasks'][task]['label'].lower()}.", st.line, "Métricas possíveis: " + ", ".join(valid))

        elif isinstance(st, Export):
            ext = ".py" if st.fmt == "python" else ".ipynb"
            if not st.path.endswith(ext):
                err(f"Um ficheiro '{st.fmt}' deve terminar em {ext}.", st.line)

    if ds and not models:
        warn("O programa não declara nenhum modelo.", ds.line)
    for name, m in models.items():
        if name not in trained:
            warn(f"O modelo '{name}' nunca é treinado.", m.line, f"Acrescente: train {name}")
    diags.sort(key=lambda d: d.line or 0)    # estável: mantém a ordem dentro da mesma linha
    return diags


# =============================================================================
# 6. Compatibilidade dataset x algoritmo (cartões da IDE)
# =============================================================================
def algorithm_compatibility(task, profile=None, normalize=False, kb: dict = KB) -> dict:
    """Para cada algoritmo: nível (green/yellow/red) e motivos, para a IDE."""
    out = {}
    for key, algo in kb["algorithms"].items():
        level, reasons = "green", []
        if task and task not in algo["tasks"]:
            level = "red"
            valid = ", ".join(kb["tasks"][t]["label"].lower() for t in algo["tasks"])
            reasons.append(f"Não serve para {kb['tasks'][task]['label'].lower()}; serve para {valid}.")
        else:
            if algo["scaling"] == "required":
                if normalize:
                    reasons.append("Exige normalização, que está ativa.")
                else:
                    level = "yellow"
                    reasons.append("Exige normalização: ative-a no passo Pré-processamento.")
            elif algo["scaling"] == "recommended":
                reasons.append("Funciona melhor com as variáveis normalizadas.")
            if profile and profile["n_rows"] < algo["min_rows"]:
                level = "yellow"
                reasons.append(f"O dataset tem {profile['n_rows']} linhas; recomendado: {algo['min_rows']}+.")
            if not reasons:
                reasons.append("Compatível com a tarefa e com os dados.")
        out[key] = {"label": algo["label"], "level": level, "reasons": reasons}
    return out


# =============================================================================
# 7. Gerador de código (AST -> Python / notebook)
# =============================================================================
@dataclass
class Block:
    title: str
    text: str      # explicação (vira célula de texto no notebook)
    code: str


@dataclass
class Bundle:
    imports: list
    blocks: list
    exports: list


# algoritmo -> (módulo, classe de classificação, classe de regressão, argumentos fixos)
SKLEARN = {
    "linear_regression": ("sklearn.linear_model", None, "LinearRegression", {}),
    "logistic_regression": ("sklearn.linear_model", "LogisticRegression", None, {}),
    "decision_tree": ("sklearn.tree", "DecisionTreeClassifier", "DecisionTreeRegressor", {"random_state": 42}),
    "random_forest": ("sklearn.ensemble", "RandomForestClassifier", "RandomForestRegressor", {"random_state": 42}),
    "knn": ("sklearn.neighbors", "KNeighborsClassifier", "KNeighborsRegressor", {}),
    "svm": ("sklearn.svm", "SVC", None, {}),
    "kmeans": ("sklearn.cluster", "KMeans", None, {"n_init": 10, "random_state": 42}),
}
METRIC_FUNC = {
    "accuracy": ("accuracy_score", "{f}({y}, {p})"),
    "precision": ("precision_score", "{f}({y}, {p}, average='macro', zero_division=0)"),
    "recall": ("recall_score", "{f}({y}, {p}, average='macro', zero_division=0)"),
    "f1": ("f1_score", "{f}({y}, {p}, average='macro', zero_division=0)"),
    "mse": ("mean_squared_error", "{f}({y}, {p})"),
    "rmse": ("mean_squared_error", "{f}({y}, {p}) ** 0.5"),
    "r2": ("r2_score", "{f}({y}, {p})"),
}


class CodeGen:
    def __init__(self, program: Program, kb: dict = KB):
        self.prog, self.kb = program, kb
        self.imports: list = []
        self.blocks: list = []
        self.exports: list = []
        self.ds: Optional[Dataset] = None
        self.models: dict = {}
        self.split_done = False
        self.label_encoded = False

    # -- utilitários --
    def imp(self, line):
        if line not in self.imports:
            self.imports.append(line)

    @property
    def supervised(self):
        return self.ds.task in ("classification", "regression")

    def cols_expr(self, scope: Scope, frame: str) -> str:
        if scope.kind == "column":
            return repr([scope.name])
        return f"{frame}.select_dtypes(\"number\").columns"

    # -- percurso --
    def generate(self) -> Bundle:
        self.imp("import pandas as pd")
        for st in self.prog.statements:
            getattr(self, "gen_" + type(st).__name__.lower())(st)
        return Bundle(self.imports, self.blocks, self.exports)

    def gen_dataset(self, d: Dataset):
        self.ds = d
        lines = [f"df = pd.read_csv({d.path!r})", "print(df.shape)"]
        if self.supervised:
            lines.append(f"target = {d.target!r}")
        if d.features:
            lines.append(f"features = {d.features!r}")
        else:
            excl = " if c != target" if self.supervised else ""
            lines.append(f"features = [c for c in df.columns{excl}]")
        if self.supervised:
            lines += ["df = df.dropna(subset=[target])    # linhas sem alvo não servem para treinar",
                      "y = df[target]"]
        lines.append("X = df[features].copy()")
        task = self.kb["tasks"][d.task]
        text = (f"Carrega o ficheiro `{d.path}` e separa as variáveis de entrada (`X`)"
                + (f" da coluna alvo `{d.target}` (`y`), que é o que queremos prever." if self.supervised
                   else ". Neste problema de agrupamento não há coluna alvo.")
                + f"\n\nTarefa: **{task['label']}**. {task['help']}")
        self.blocks.append(Block(f"Dados: {d.name}", text, "\n".join(lines)))

    def gen_preprocess(self, p: Preprocess):
        self.split_done = True
        pre, split, post, text = [], None, [], []
        drops = [o for o in p.ops if isinstance(o, FillMissing) and o.method == "drop"]
        fills = [o for o in p.ops if isinstance(o, FillMissing) and o.method != "drop"]
        for o in drops:
            ce = "X.columns" if o.scope.kind == "all" else self.cols_expr(o.scope, "X")
            pre += [f"mask = X[{ce}].notna().all(axis=1)",
                    "X = X[mask]" + ("; y = y[mask]" if self.supervised else "")]
            text.append("remove as linhas com valores em falta")
        if any(isinstance(o, Encode) for o in p.ops):
            pre.append("X = pd.get_dummies(X)    # texto -> colunas numéricas (0/1)")
            text.append("converte as categorias de texto em números")
        if self.supervised:
            sp = next((o for o in p.ops if isinstance(o, Split)), Split(0.8, 0.2))
            self.imp("from sklearn.model_selection import train_test_split")
            split = (f"X_train, X_test, y_train, y_test = train_test_split(\n"
                     f"    X, y, test_size={round(sp.test, 6)}, random_state={sp.seed if sp.seed is not None else 42})")
            text.append(f"separa {round(sp.train * 100)}% dos dados para treino e {round(sp.test * 100)}% para teste")
        else:
            split = "X_train = X"
        # preencher / normalizar só com estatísticas do treino (evita fuga de informação)
        order = [o for o in p.ops if o in fills or isinstance(o, Normalize)]
        for o in order:
            ce = self.cols_expr(o.scope, "X_train")
            frames = ["X_train"] + (["X_test"] if self.supervised else [])
            post.append(f"cols = {ce}")
            if isinstance(o, FillMissing):
                fn = {"mean": ".mean()", "median": ".median()", "mode": ".mode().iloc[0]"}[o.method]
                post.append(f"fill_values = X_train[cols]{fn}")
                post += [f"{f}[cols] = {f}[cols].fillna(fill_values)" for f in frames]
                text.append(f"preenche valores em falta com {'a média' if o.method == 'mean' else 'a mediana' if o.method == 'median' else 'o valor mais frequente'} do treino")
            else:
                self.imp("from sklearn.preprocessing import StandardScaler")
                post.append("to_float = {c: \"float64\" for c in cols}")
                post += [f"{f} = {f}.astype(to_float)" for f in frames]
                post.append("scaler = StandardScaler().fit(X_train[cols])")
                post += [f"{f}[cols] = scaler.transform({f}[cols])" for f in frames]
                text.append("normaliza as variáveis (média 0, desvio-padrão 1) usando só o treino")
        code = "\n".join(pre + ([split] if split else []) + post)
        expl = ("Este bloco " + "; ".join(text) + "." if text else "") if text else ""
        self.blocks.append(Block("Pré-processamento", expl, code))

    def ensure_split(self):
        """Sem bloco preprocess, aplica a divisão treino/teste padrão (80/20)."""
        if not self.split_done:
            self.gen_preprocess(Preprocess([]))
            self.blocks[-1].title = "Divisão treino/teste (padrão)"

    def gen_model(self, m: Model):
        self.ensure_split()
        algo = self.kb["algorithms"][m.algorithm]
        given = {s.name: s.value for s in m.settings}
        params = {k: given.get(k, v["default"]) for k, v in algo["params"].items()}
        learn = algo["learn"]
        text = f"**{algo['label']}**. {learn['summary']}\n\n*Quando usar:* {learn['when']}\n\n*Cuidado:* {learn['caution']}"
        if m.algorithm == "neural_network":
            self.imp("from tensorflow import keras")
            lines = ["keras.utils.set_random_seed(42)", f"{m.name} = keras.Sequential([",
                     "    keras.Input(shape=(X_train.shape[1],)),"]
            lines += [f"    keras.layers.Dense({ly.units}, activation={ly.activation!r})," for ly in m.layers]
            last = m.layers[-1]
            loss = "mse" if self.ds.task == "regression" else (
                "binary_crossentropy" if last.units == 1 else "sparse_categorical_crossentropy")
            metrics = "" if self.ds.task == "regression" else ", metrics=[\"accuracy\"]"
            lines += ["])", f"{m.name}.compile(optimizer=keras.optimizers.Adam(learning_rate={params['learning_rate']}), loss={loss!r}{metrics})"]
            code = "\n".join(lines)
        else:
            module, cls_c, cls_r, fixed = SKLEARN[m.algorithm]
            cls = cls_c if (self.ds.task != "regression" and cls_c) else cls_r
            self.imp(f"from {module} import {cls}")
            kwargs = {algo["params"][k]["sklearn"]: v for k, v in params.items() if v is not None}
            kwargs.update(fixed)
            args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
            code = f"{m.name} = {cls}({args})"
        self.models[m.name] = m
        self.blocks.append(Block(f"Modelo: {m.name}", text, code))

    def gen_train(self, t: Train):
        m = self.models[t.model]
        n = m.name
        if m.algorithm == "kmeans":
            code = f"labels_{n} = {n}.fit_predict(X_train)"
        elif m.algorithm == "neural_network":
            given = {s.name: s.value for s in m.settings}
            ep = given.get("epochs", 50)
            bs = given.get("batch_size", 32)
            lines = []
            y_fit = "y_train"
            if self.ds.task == "classification":
                if not self.label_encoded:
                    self.imp("from sklearn.preprocessing import LabelEncoder")
                    lines += ["label_encoder = LabelEncoder()",
                              "y_train_enc = label_encoder.fit_transform(y_train)",
                              "y_test_enc = label_encoder.transform(y_test)"]
                    self.label_encoded = True
                y_fit = "y_train_enc"
            lines.append(f"{n}.fit(X_train.astype(\"float32\"), {y_fit}, epochs={ep}, batch_size={bs}, verbose=0)")
            code = "\n".join(lines)
        else:
            code = f"{n}.fit(X_train, y_train)"
        self.blocks.append(Block(f"Treino: {n}", "Ajusta o modelo aos dados de treino.", code))

    def gen_evaluate(self, e: Evaluate):
        m = self.models[e.model]
        n = m.name
        lines = []
        if m.algorithm == "kmeans":
            y_true, pred = None, f"labels_{n}"
        elif m.algorithm == "neural_network":
            if self.ds.task == "classification":
                self.imp("import numpy as np")
                lines.append(f"probs_{n} = {n}.predict(X_test.astype(\"float32\"), verbose=0)")
                single = m.layers[-1].units == 1
                lines.append(f"pred_{n} = (probs_{n}.ravel() > 0.5).astype(int)" if single
                             else f"pred_{n} = np.argmax(probs_{n}, axis=1)")
                y_true = "y_test_enc"
            else:
                lines.append(f"pred_{n} = {n}.predict(X_test.astype(\"float32\"), verbose=0).ravel()")
                y_true = "y_test"
            pred = f"pred_{n}"
        else:
            lines.append(f"pred_{n} = {n}.predict(X_test)")
            y_true, pred = "y_test", f"pred_{n}"
        helps = []
        for met in e.metrics:
            helps.append(f"- **{met}**: {self.kb['metrics'][met]['help']}")
            if met == "silhouette":
                self.imp("from sklearn.metrics import silhouette_score")
                expr = f"silhouette_score(X_train, {pred})"
            else:
                fname, tmpl = METRIC_FUNC[met]
                self.imp(f"from sklearn.metrics import {fname}")
                expr = tmpl.format(f=fname, y=y_true, p=pred)
            lines.append(f"print(f\"[{n}] {met}: {{{expr}:.4f}}\")")
        text = "Mede o desempenho em dados que o modelo nunca viu.\n\n" + "\n".join(helps)
        self.blocks.append(Block(f"Avaliação: {n}", text, "\n".join(lines)))

    def gen_export(self, x: Export):
        self.exports.append((x.fmt, x.path))


def generate(program: Program, kb: dict = KB) -> Bundle:
    return CodeGen(program, kb).generate()


def _sorted_imports(imports):
    return sorted(set(imports), key=lambda s: (not s.startswith("import"), s))


def to_python(bundle: Bundle) -> str:
    out = ["# Gerado automaticamente pelo Blub.", "", *_sorted_imports(bundle.imports), ""]
    for b in bundle.blocks:
        out += ["", "# " + "=" * 70, f"# {b.title}", "# " + "=" * 70, b.code]
    return "\n".join(out).rstrip() + "\n"


def to_notebook(bundle: Bundle) -> str:
    """Notebook (nbformat 4) pronto para abrir no Google Colab."""
    def src(text):
        lines = text.split("\n")
        return [l + "\n" for l in lines[:-1]] + [lines[-1]]

    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": src(text)}

    def code(text):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(text)}

    upload = ("# No Google Colab, carregue aqui o ficheiro do dataset (CSV).\n"
              "try:\n    from google.colab import files\n    files.upload()\nexcept ImportError:\n    pass")
    cells = [md("# Projeto Blub\n\nNotebook gerado automaticamente. Execute as células por ordem."),
             code(upload), code("\n".join(_sorted_imports(bundle.imports)))]
    for b in bundle.blocks:
        cells.append(md(f"## {b.title}" + (f"\n\n{b.text}" if b.text else "")))
        cells.append(code(b.code))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}, "colab": {"provenance": []}}}
    return json.dumps(nb, ensure_ascii=False, indent=1)


# =============================================================================
# 8. API de alto nível
# =============================================================================
@dataclass
class Result:
    ok: bool
    diagnostics: list
    program: Optional[Program] = None
    python: str = ""
    notebook: str = ""
    exports: list = field(default_factory=list)


def translate(source: str, profile: Optional[dict] = None, kb: dict = KB) -> Result:
    """Texto Blub -> diagnósticos + código Python + notebook."""
    try:
        program = parse(source)
    except BlubSyntaxError as e:
        hint = e.context if source.strip() and e.context.strip() else None
        return Result(False, [Diagnostic("error", f"Coluna {e.column}: {e.message}", e.line, hint)])
    diags = analyze(program, profile, kb)
    if any(d.level == "error" for d in diags):
        return Result(False, diags, program)
    bundle = generate(program, kb)
    return Result(True, diags, program, to_python(bundle), to_notebook(bundle), bundle.exports)


# -- Construtor de programa: estado da interface (dict) -> texto Blub --------
_ID = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


def _ident(name: str) -> str:
    if not _ID.match(str(name)):
        raise ValueError(f"'{name}' não é um nome válido (use letras, números e _).")
    return str(name)


def _lit(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    return repr(v)


def _scope(s: str) -> str:
    return s if s in ("all", "numeric") else json.dumps(s, ensure_ascii=False)


def project_to_source(p: dict) -> str:
    """Converte o estado da IDE (cliques) num programa Blub bem formado."""
    L = []
    d = p["dataset"]
    L.append(f"dataset {_ident(d['name'])} from {_lit(d['path'])} {{")
    if d.get("target"):
        L.append(f"  target: {_lit(d['target'])}")
    if d.get("task"):
        L.append(f"  task: {d['task']}")
    if d.get("features"):
        L.append("  features: [" + ", ".join(_lit(c) for c in d["features"]) + "]")
    L.append("}")
    pre = p.get("preprocess") or {}
    body = []
    for f in pre.get("fill", []):
        body.append(f"  fill_missing {_scope(f['scope'])} with {f['method']}")
    if pre.get("normalize"):
        body.append(f"  normalize {_scope(pre['normalize'])}")
    if pre.get("encode"):
        body.append("  encode categorical")
    if pre.get("split"):
        sp = pre["split"]
        body.append(f"  split train {float(sp['train'])!r} test {float(sp['test'])!r}" +
                    (f" seed {int(sp['seed'])}" if sp.get("seed") not in (None, "") else ""))
    if body:
        L += ["", "preprocess {", *body, "}"]
    for m in p.get("models", []):
        L += ["", f"model {_ident(m['name'])} = {m['algorithm']} {{"]
        for k, v in (m.get("params") or {}).items():
            if v not in (None, ""):
                L.append(f"  {_ident(k)}: {_lit(v)}")
        for ly in m.get("layers", []):
            L.append(f"  layer dense {int(ly['units'])} activation {ly['activation']}")
        L.append("}")
    L.append("")
    for name in p.get("train", []):
        L.append(f"train {_ident(name)}")
    for ev in p.get("evaluate", []):
        if ev.get("metrics"):
            L.append(f"evaluate {_ident(ev['model'])} with " + ", ".join(ev["metrics"]))
    for x in p.get("exports", []):
        L.append(f"export {x['format']} {_lit(x['path'])}")
    return "\n".join(L).rstrip() + "\n"


# =============================================================================
# 9. Linha de comandos
# =============================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Blub: valida um programa .blub e gera Python/Colab.")
    ap.add_argument("ficheiro", help="programa .blub")
    ap.add_argument("--out", help="pasta de saída (por omissão, a pasta do programa)")
    ap.add_argument("--check", action="store_true", help="só valida, não gera ficheiros")
    args = ap.parse_args(argv)

    src_path = Path(args.ficheiro)
    source = src_path.read_text(encoding="utf-8")

    # perfil do dataset, se o CSV existir junto do programa
    profile = None
    try:
        ds = next((s for s in parse(source).statements if isinstance(s, Dataset)), None)
        csv_path = (src_path.parent / ds.path) if ds else None
        if csv_path and csv_path.exists():
            profile = profile_csv(csv_path)
    except BlubSyntaxError:
        pass

    res = translate(source, profile)
    for d in res.diagnostics:
        loc = f"{src_path.name}:{d.line}" if d.line else src_path.name
        print(f"{loc}: {d.level}: {d.message}")
        if d.hint:
            print("    " + d.hint.replace("\n", "\n    "))
    if profile is None and res.program is not None:
        print("aviso: dataset não encontrado; as validações sobre os dados foram ignoradas.")
    if not res.ok:
        print("Erros encontrados; nenhum ficheiro foi gerado.")
        return 1
    if args.check:
        print("Programa válido.")
        return 0

    out_dir = Path(args.out) if args.out else src_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    exports = res.exports or [("python", src_path.stem + ".py")]
    for fmt, name in exports:
        target = out_dir / name
        target.write_text(res.python if fmt == "python" else res.notebook, encoding="utf-8")
        print(f"Gerado: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
