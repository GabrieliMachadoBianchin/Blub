"""IDE web do Blub (Flask).

A interface só envia o estado dos cliques (JSON). O servidor converte-o em
texto Blub, valida-o e traduz-o com o módulo DSL/blub.py, o mesmo que a linha
de comandos usa.

Executar:  python app.py   e abrir  http://127.0.0.1:5000
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
DSL_DIR = ROOT.parent / "DSL"
sys.path.insert(0, str(DSL_DIR))

import blub  # noqa: E402  (módulo da pasta DSL)
import config  # noqa: E402

app = Flask(__name__)
app.json.sort_keys = False      # mantém a ordem original das colunas do CSV
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
SAMPLE = DSL_DIR / "examples" / "iris.csv"


def _read_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


@app.get("/")
def index():
    return render_template(
        "index.html", app_name=config.APP_NAME, tagline=config.TAGLINE,
        theme_file=config.THEME_FILE, default_theme=config.DEFAULT_THEME)


@app.get("/api/knowledge")
def knowledge():
    return jsonify(blub.KB)


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Escolha um ficheiro CSV."), 400
    profile = blub.profile_csv_text(_read_text(f.read()))
    if not profile["columns"] or profile["n_rows"] == 0:
        return jsonify(error="O ficheiro está vazio ou não tem o formato CSV esperado."), 400
    profile["path"] = secure_filename(f.filename) or "dados.csv"
    return jsonify(profile)


@app.get("/api/sample")
def sample():
    profile = blub.profile_csv(SAMPLE)
    profile["path"] = "iris.csv"
    return jsonify(profile)


@app.get("/api/sample.csv")
def sample_csv():
    return send_file(SAMPLE, as_attachment=True, download_name="iris.csv")


@app.post("/api/compat")
def compat():
    d = request.get_json(force=True)
    return jsonify(blub.algorithm_compatibility(d.get("task"), d.get("profile"), bool(d.get("normalize"))))


@app.post("/api/compile")
def compile_project():
    d = request.get_json(force=True)
    try:
        source = blub.project_to_source(d["project"])
    except (KeyError, ValueError) as e:
        return jsonify(ok=False, source="", diagnostics=[
            {"level": "error", "message": str(e), "line": None, "hint": None}])
    res = blub.translate(source, d.get("profile"))
    return jsonify(ok=res.ok, source=source, python=res.python, notebook=res.notebook,
                   diagnostics=[x.to_dict() for x in res.diagnostics])


if __name__ == "__main__":
    app.run(debug=True)
