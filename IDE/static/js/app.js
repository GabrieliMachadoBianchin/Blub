/* IDE Blub - interface por etapas.
 * O utilizador só clica; cada ação atualiza o estado, que é enviado ao servidor
 * (/api/compile) e convertido em programa Blub, validado e traduzido. */
(() => {
  "use strict";

  const STEPS = [
    { id: "aprender", label: "Aprender" },
    { id: "dados", label: "Dados" },
    { id: "pre", label: "Pré-processamento" },
    { id: "modelo", label: "Modelo" },
    { id: "avaliar", label: "Treino e avaliação" },
    { id: "exportar", label: "Exportar" },
  ];
  const SHORT = { linear_regression: "linear", logistic_regression: "logistica", decision_tree: "arvore",
    random_forest: "floresta", knn: "knn", svm: "svm", kmeans: "kmeans", neural_network: "rede" };
  const DEFAULT_METRICS = { classification: ["accuracy", "f1"], regression: ["r2", "rmse"], clustering: ["silhouette"] };
  const MISSING_OPTIONS = [["none", "Não tratar"], ["mean", "Preencher com a média"],
    ["median", "Preencher com a mediana"], ["mode", "Preencher com o valor mais frequente"],
    ["drop", "Remover as linhas incompletas"]];

  const state = {
    step: 0, kb: null, profile: null, result: null, visited: new Set([0]),
    dataset: { name: "dados", path: "", target: "", task: "", features: null },
    pre: { missing: "none", encode: false, normalize: false, trainPct: 80, seed: 42 },
    models: [], metrics: [],
  };

  const $ = (sel) => document.querySelector(sel);

  /* ---- utilitários ---------------------------------------------------- */
  function h(tag, attrs = {}, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "class") el.className = v;
      else if (["value", "checked", "disabled", "selected"].includes(k)) el[k] = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  async function api(url, body) {
    let opt = {};
    if (body instanceof FormData) opt = { method: "POST", body };
    else if (body) opt = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const r = await fetch(url, opt);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || "Erro no servidor.");
    return data;
  }

  function download(name, text, type) {
    const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
    document.body.append(a);
    a.click();
    a.remove();
  }

  const concept = (id) => (state.kb.concepts.find((c) => c.id === id) || {}).text || "";
  const isSupervised = () => ["classification", "regression"].includes(state.dataset.task);
  const columnNames = () => (state.profile ? Object.keys(state.profile.columns) : []);
  const featureNames = () => columnNames().filter((c) => c !== state.dataset.target || !isSupervised());
  const baseName = () => state.dataset.name || "projeto";
  const pager = (prev, next) => h("div", { class: "pager" },
    prev ? h("button", { class: "btn btn-quiet", onclick: () => go(state.step - 1) }, "Voltar") : h("span"),
    next ? h("button", { class: "btn", onclick: () => go(state.step + 1) }, "Continuar") : h("span"));

  /* ---- projeto (estado -> JSON enviado ao servidor) -------------------- */
  function project() {
    const d = state.dataset, pre = state.pre, fill = [];
    if (pre.missing === "drop") fill.push({ scope: "all", method: "drop" });
    else if (pre.missing !== "none") fill.push({ scope: "numeric", method: pre.missing });
    const trained = state.models.filter((m) => m.train);
    return {
      dataset: { name: d.name, path: d.path, target: isSupervised() ? d.target : null, task: d.task,
        features: d.features && d.features.length ? d.features : null },
      preprocess: { fill, normalize: pre.normalize ? "numeric" : null, encode: pre.encode,
        split: isSupervised() ? { train: pre.trainPct / 100, test: (100 - pre.trainPct) / 100, seed: pre.seed } : null },
      models: state.models.map((m) => ({ name: m.name, algorithm: m.algorithm, params: m.params, layers: m.layers })),
      train: trained.map((m) => m.name),
      evaluate: state.metrics.length ? trained.map((m) => ({ model: m.name, metrics: state.metrics })) : [],
      exports: [{ format: "python", path: baseName() + ".py" }, { format: "colab", path: baseName() + ".ipynb" }],
    };
  }

  let compileTimer = null, compileSeq = 0;
  function scheduleCompile() {
    clearTimeout(compileTimer);
    compileTimer = setTimeout(compile, 250);
  }

  async function compile() {
    const d = state.dataset;
    if (!state.profile || !d.task || (isSupervised() && !d.target)) {
      state.result = null;
      return updateLive();
    }
    const seq = ++compileSeq;
    try {
      const res = await api("/api/compile", { project: project(), profile: state.profile });
      if (seq === compileSeq) { state.result = res; updateLive(); }
    } catch (e) {
      state.result = { ok: false, source: "", diagnostics: [{ level: "error", message: e.message }] };
      updateLive();
    }
  }

  function updateLive() {
    const r = state.result, box = $("#diagnostics");
    box.replaceChildren();
    const label = { error: "Erro", warning: "Aviso", info: "Dica" };
    if (!r) box.append(h("p", { class: "muted small" }, "Carregue um dataset e escolha a tarefa para ver a validação."));
    else if (!r.diagnostics.length) box.append(h("p", { class: "status-ok" }, "Tudo certo: nenhum aviso."));
    else for (const d of r.diagnostics) box.append(h("div", { class: "diag " + d.level },
      h("div", {}, h("strong", {}, label[d.level] + ": "), d.message),
      d.line ? h("div", { class: "where" }, "Linha " + d.line + " do programa") : null,
      d.hint ? h("div", { class: "hint" }, d.hint) : null));
    $("#program").textContent = r && r.source ? r.source : "(ainda sem programa)";
    const errors = r ? r.diagnostics.filter((x) => x.level === "error").length : 0;
    document.querySelectorAll(".js-status").forEach((el) => {
      el.className = "js-status " + (r && r.ok ? "status-ok" : "muted");
      el.textContent = !r ? "Complete a etapa Dados para validar o programa."
        : r.ok ? "Programa válido." : `Há ${errors} erro(s) a corrigir (ver Avisos).`;
    });
    document.querySelectorAll(".needs-ok").forEach((b) => { b.disabled = !(r && r.ok); });
    renderStepper();
  }

  /* ---- navegação ------------------------------------------------------ */
  function stepDone(i) {
    const d = state.dataset;
    if (i === 1) return !!(state.profile && d.task && (!isSupervised() || d.target));
    if (i === 3) return state.models.length > 0;
    return state.visited.has(i) && i < state.step;
  }

  function renderStepper() {
    const nav = $("#stepper");
    nav.replaceChildren(...STEPS.map((s, i) => h("button", {
      type: "button", class: "step" + (i === state.step ? " current" : "") + (stepDone(i) && i !== state.step ? " done" : ""),
      onclick: () => go(i), "aria-current": i === state.step ? "step" : null },
      h("span", { class: "bubble" }, stepDone(i) && i !== state.step ? "✓" : String(i + 1)),
      h("span", { class: "label" }, s.label))));
  }

  let renderSeq = 0;
  async function render() {
    const seq = ++renderSeq, main = $("#main");
    const view = await VIEWS[STEPS[state.step].id]();
    if (seq !== renderSeq) return;
    main.replaceChildren(view);
    renderStepper();
    updateLive();
  }

  function go(i) {
    state.step = Math.max(0, Math.min(STEPS.length - 1, i));
    state.visited.add(state.step);
    render().then(() => { $("#main").focus({ preventScroll: true }); window.scrollTo({ top: 0 }); });
  }

  /* ---- etapa 1: aprender ---------------------------------------------- */
  function viewLearn() {
    const kb = state.kb;
    const quiz = kb.quiz.map((q) => {
      const fb = h("p", { class: "small muted" });
      const opts = q.options.map((o, i) => h("button", { type: "button", class: "choice quiz-opt", onclick: (e) => {
        opts.forEach((b, j) => { b.disabled = true; if (j === q.answer) b.classList.add("right"); });
        if (i !== q.answer) e.currentTarget.classList.add("wrong");
        fb.textContent = (i === q.answer ? "Certo. " : "Não é bem assim. ") + q.why;
      } }, o));
      return h("div", { class: "card" }, h("p", { class: "quiz-q" }, q.q), opts, fb);
    });
    return h("div", {},
      h("h1", {}, "Antes de começar"),
      h("p", {}, "Cada algoritmo faz suposições sobre os dados. Perceber as ideias abaixo ajuda a escolher bem e a interpretar os resultados, em vez de usar os modelos às cegas."),
      h("div", { class: "stack" }, kb.concepts.map((c) => h("div", { class: "card" }, h("h3", {}, c.title), h("p", {}, c.text)))),
      h("h2", { style: "margin-top:2rem" }, "Os algoritmos"),
      h("div", { class: "stack" }, Object.values(kb.algorithms).map((a) => h("details", { class: "card" },
        h("summary", {}, a.label),
        h("p", {}, a.learn.summary),
        h("p", {}, h("strong", {}, "Quando usar: "), a.learn.when),
        h("p", {}, h("strong", {}, "Cuidado: "), a.learn.caution)))),
      h("h2", { style: "margin-top:2rem" }, "Teste o que aprendeu"),
      h("div", { class: "stack" }, quiz),
      pager(false, true));
  }

  /* ---- etapa 2: dados ------------------------------------------------- */
  function loadProfile(p) {
    const d = state.dataset, cols = Object.entries(p.columns);
    state.profile = p;
    d.path = p.path;
    d.name = p.path.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_]/g, "_").replace(/^(\d)/, "d_$1") || "dados";
    d.features = null;
    const last = cols[cols.length - 1];
    d.target = last ? last[0] : "";
    d.task = last && (last[1].dtype === "categorical" || last[1].unique <= 20) ? "classification" : "regression";
    state.metrics = DEFAULT_METRICS[d.task].slice();
    const feats = cols.filter(([c]) => c !== d.target);
    state.pre.encode = feats.some(([, v]) => v.dtype === "categorical");
    state.pre.missing = feats.some(([, v]) => v.dtype === "numeric" && v.missing > 0) ? "mean" : "none";
    state.pre.normalize = false;
    state.models = [];
    scheduleCompile();
    render();
  }

  function table(headers, rows) {
    return h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, headers.map((x) => h("th", {}, x)))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", {}, c)))))));
  }

  function viewData() {
    const d = state.dataset, p = state.profile, notice = h("p", { class: "small", role: "status" });
    const fileInput = h("input", { type: "file", accept: ".csv,text/csv", hidden: true, onchange: async () => {
      const f = fileInput.files[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      try { loadProfile(await api("/api/upload", fd)); } catch (e) { notice.textContent = e.message; }
    } });
    const parts = [
      h("h1", {}, "Os seus dados"),
      h("p", {}, "Carregue um ficheiro CSV. O Blub analisa as colunas para dizer quais os algoritmos compatíveis. O ficheiro não é guardado."),
      h("div", { class: "row" }, fileInput,
        h("button", { class: "btn", type: "button", onclick: () => fileInput.click() }, "Carregar CSV"),
        h("button", { class: "btn btn-quiet", type: "button", onclick: async () => {
          try { loadProfile(await api("/api/sample")); } catch (e) { notice.textContent = e.message; } } }, "Usar exemplo Iris"),
        h("a", { href: "/api/sample.csv", class: "small" }, "Baixar iris.csv")),
      notice,
    ];
    if (p) {
      parts.push(
        h("div", { class: "card", style: "margin-top:1rem" },
          h("h2", {}, d.path), h("p", { class: "muted" }, `${p.n_rows} linhas · ${Object.keys(p.columns).length} colunas`),
          table(["Coluna", "Tipo", "Em falta", "Valores diferentes"], Object.entries(p.columns).map(([c, v]) =>
            [c, h("span", { class: "badge" }, v.dtype === "numeric" ? "Número" : "Texto"), v.missing, v.unique])),
          h("p", { class: "muted small", style: "margin-top:1rem" }, "Primeiras linhas"),
          table(p.preview.columns, p.preview.rows)),
        h("h2", { style: "margin-top:2rem" }, "O que quer fazer?"),
        h("div", { class: "grid-2" }, Object.entries(state.kb.tasks).map(([k, t]) => h("button", {
          type: "button", class: "choice" + (d.task === k ? " selected" : ""), onclick: () => {
            d.task = k; state.metrics = DEFAULT_METRICS[k].slice(); scheduleCompile(); render(); } },
          h("h3", {}, t.label), h("p", { class: "reason" }, t.help)))));
      if (isSupervised()) {
        parts.push(h("div", { class: "card", style: "margin-top:1rem" },
          h("label", { class: "field" }, "Coluna a prever (alvo)",
            h("select", { onchange: (e) => { d.target = e.target.value; d.features = null; scheduleCompile(); render(); } },
              Object.keys(p.columns).map((c) => h("option", { value: c, selected: c === d.target }, c))),
            h("span", { class: "field-help" }, "É o valor que o modelo vai aprender a prever."))));
      }
      const feats = featureNames(), sel = new Set(d.features || feats);
      parts.push(h("details", { class: "card", style: "margin-top:1rem" },
        h("summary", {}, `Variáveis de entrada (${sel.size} de ${feats.length})`),
        h("div", { class: "stack" }, feats.map((c) => h("label", { class: "check" },
          h("input", { type: "checkbox", checked: sel.has(c), onchange: (e) => {
            e.target.checked ? sel.add(c) : sel.delete(c);
            d.features = sel.size === feats.length ? null : feats.filter((x) => sel.has(x));
            scheduleCompile(); } }), c)))));
    }
    parts.push(pager(true, !!p));
    return h("div", {}, parts);
  }

  /* ---- etapa 3: pré-processamento --------------------------------------- */
  function viewPre() {
    const pre = state.pre, p = state.profile;
    if (!p) return h("div", {}, h("h1", {}, "Pré-processamento"), h("p", {}, "Carregue primeiro os dados na etapa anterior."), pager(true, false));
    const feats = featureNames().map((c) => [c, p.columns[c]]);
    const withMissing = feats.filter(([, v]) => v.missing > 0), cats = feats.filter(([, v]) => v.dtype === "categorical");
    const split = h("span", {}, "");
    const setSplit = () => { split.textContent = `Treino: ${pre.trainPct}% · Teste: ${100 - pre.trainPct}%`; };
    setSplit();
    const parts = [
      h("h1", {}, "Pré-processamento"),
      h("p", {}, "Prepare os dados para os algoritmos. Cada opção diz porquê. As sugestões foram escolhidas com base nos seus dados."),
      h("div", { class: "card" }, h("h3", {}, "Valores em falta"),
        h("p", { class: "muted" }, withMissing.length
          ? "Colunas com células vazias: " + withMissing.map(([c, v]) => `${c} (${v.missing})`).join(", ") + "."
          : "Não há valores em falta nas variáveis de entrada."),
        h("label", { class: "field" }, "Como tratar",
          h("select", { onchange: (e) => { pre.missing = e.target.value; scheduleCompile(); } },
            MISSING_OPTIONS.map(([v, l]) => h("option", { value: v, selected: v === pre.missing }, l))),
          h("span", { class: "field-help" }, concept("missing")))),
      h("div", { class: "card" }, h("h3", {}, "Texto em números"),
        h("p", { class: "muted" }, cats.length ? "Colunas de texto: " + cats.map(([c]) => c).join(", ") + "." : "Não há colunas de texto nas variáveis de entrada."),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: pre.encode, onchange: (e) => { pre.encode = e.target.checked; scheduleCompile(); } }),
          h("span", {}, "Converter categorias em números", h("br"), h("span", { class: "field-help" }, "Os algoritmos só aceitam números. Cada categoria passa a ser uma coluna com 0 ou 1.")))),
      h("div", { class: "card" }, h("h3", {}, "Normalização"),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: pre.normalize, onchange: (e) => { pre.normalize = e.target.checked; scheduleCompile(); } }),
          h("span", {}, "Normalizar as variáveis numéricas", h("br"), h("span", { class: "field-help" }, concept("scaling"))))),
    ];
    if (isSupervised()) {
      parts.push(h("div", { class: "card" }, h("h3", {}, "Treino e teste"),
        h("label", { class: "field" }, split,
          h("input", { type: "range", min: 50, max: 95, step: 5, value: pre.trainPct, oninput: (e) => {
            pre.trainPct = parseInt(e.target.value, 10); setSplit(); scheduleCompile(); } }),
          h("span", { class: "field-help" }, concept("split"))),
        h("label", { class: "field", style: "margin-top:.8rem" }, "Semente aleatória",
          h("input", { type: "number", min: 0, value: pre.seed, oninput: (e) => {
            pre.seed = e.target.value === "" ? null : parseInt(e.target.value, 10); scheduleCompile(); } }),
          h("span", { class: "field-help" }, "Com a mesma semente, a divisão dos dados é sempre igual, e os resultados repetem-se."))));
    }
    parts.push(pager(true, true));
    return h("div", { class: "stack" }, parts);
  }

  /* ---- etapa 4: modelo ------------------------------------------------- */
  function defaultLayers() {
    const t = state.dataset.task, col = state.profile && state.profile.columns[state.dataset.target];
    if (t === "regression") return [{ units: 16, activation: "relu" }, { units: 1, activation: "linear" }];
    const k = col ? col.unique : 3;
    return [{ units: 16, activation: "relu" }, k === 2 ? { units: 1, activation: "sigmoid" } : { units: k, activation: "softmax" }];
  }

  function uniqueName(algo) {
    let n = 1;
    while (state.models.some((m) => m.name === SHORT[algo] + n)) n++;
    return SHORT[algo] + n;
  }

  function modelEditor(m) {
    const algo = state.kb.algorithms[m.algorithm];
    const fields = Object.entries(algo.params).map(([key, spec]) => {
      const help = h("span", { class: "field-help" }, spec.help);
      if (spec.type === "string") {
        return h("label", { class: "field" }, key, h("select", { onchange: (e) => {
          e.target.value ? (m.params[key] = e.target.value) : delete m.params[key]; scheduleCompile(); } },
          h("option", { value: "" }, `(padrão: ${spec.default})`),
          spec.choices.map((c) => h("option", { value: c, selected: m.params[key] === c }, c))), help);
      }
      return h("label", { class: "field" }, key, h("input", { type: "number", min: spec.min, max: spec.max,
        step: spec.type === "int" ? 1 : "any", placeholder: spec.default === null ? "automático" : String(spec.default),
        value: m.params[key] === undefined ? "" : m.params[key], oninput: (e) => {
          const v = e.target.value;
          if (v === "") delete m.params[key]; else m.params[key] = spec.type === "int" ? parseInt(v, 10) : parseFloat(v);
          scheduleCompile(); } }), help);
    });
    let layers = null;
    if (m.algorithm === "neural_network") {
      layers = h("div", {}, h("h3", { style: "margin-top:1rem" }, "Camadas"),
        h("p", { class: "field-help" }, "A última camada dá a resposta: classificação usa softmax (ou sigmoid com 2 classes); regressão usa 1 unidade linear."),
        m.layers.map((ly, i) => h("div", { class: "layer-row" },
          h("label", { class: "field" }, "Unidades", h("input", { type: "number", min: 1, value: ly.units, oninput: (e) => { ly.units = parseInt(e.target.value, 10) || 0; scheduleCompile(); } })),
          h("label", { class: "field" }, "Ativação", h("select", { onchange: (e) => { ly.activation = e.target.value; scheduleCompile(); } },
            ["relu", "sigmoid", "tanh", "softmax", "linear"].map((a) => h("option", { value: a, selected: a === ly.activation }, a)))),
          h("button", { type: "button", class: "btn btn-quiet btn-small", onclick: () => { m.layers.splice(i, 1); scheduleCompile(); render(); } }, "Remover"))),
        h("button", { type: "button", class: "btn btn-quiet btn-small", style: "margin-top:.6rem", onclick: () => {
          m.layers.splice(Math.max(m.layers.length - 1, 0), 0, { units: 16, activation: "relu" }); scheduleCompile(); render(); } }, "Adicionar camada"));
    }
    return h("div", { class: "card" },
      h("div", { class: "row between" }, h("h3", {}, algo.label),
        h("button", { type: "button", class: "btn btn-danger btn-small", onclick: () => {
          state.models = state.models.filter((x) => x !== m); scheduleCompile(); render(); } }, "Remover")),
      h("label", { class: "field" }, "Nome do modelo",
        h("input", { type: "text", value: m.name, oninput: (e) => { m.name = e.target.value.trim(); scheduleCompile(); } }),
        h("span", { class: "field-help" }, "Letras, números e _ (sem espaços ou acentos).")),
      fields.length ? h("div", { class: "stack", style: "margin-top:.8rem" }, fields) : h("p", { class: "muted small" }, "Este algoritmo não tem parâmetros para ajustar."),
      layers);
  }

  async function viewModel() {
    const d = state.dataset, kb = state.kb;
    let compat = {};
    if (state.profile && d.task) {
      try { compat = await api("/api/compat", { task: d.task, profile: state.profile, normalize: state.pre.normalize }); } catch (e) { /* sem compatibilidade */ }
    }
    const cards = Object.entries(kb.algorithms).map(([key, a]) => {
      const c = compat[key] || { level: "green", reasons: [] };
      return h("button", { type: "button", class: "choice", disabled: c.level === "red", onclick: () => {
        const m = { name: uniqueName(key), algorithm: key, params: {}, layers: key === "neural_network" ? defaultLayers() : [], train: true };
        state.models.push(m); scheduleCompile(); render(); } },
        h("h3", {}, h("span", { class: "dot " + c.level }), a.label),
        h("p", { class: "reason" }, a.learn.summary),
        c.reasons.map((r) => h("p", { class: "reason" }, r)));
    });
    return h("div", { class: "stack" },
      h("h1", {}, "Escolha o modelo"),
      h("p", {}, state.profile && d.task
        ? "O ponto verde indica um algoritmo compatível com os seus dados; amarelo, que precisa de atenção; vermelho, que não serve para a tarefa escolhida."
        : "Carregue os dados e escolha a tarefa para ver a compatibilidade de cada algoritmo."),
      h("div", { class: "grid-2" }, cards),
      h("h2", { style: "margin-top:2rem" }, "Modelos escolhidos"),
      state.models.length ? state.models.map(modelEditor) : h("p", { class: "muted" }, "Ainda não escolheu nenhum modelo. Clique num cartão acima para o adicionar."),
      pager(true, true));
  }

  /* ---- etapa 5: treino e avaliação -------------------------------------- */
  function viewEval() {
    const task = state.dataset.task, kb = state.kb;
    const metrics = Object.entries(kb.metrics).filter(([, m]) => !task || m.tasks.includes(task));
    return h("div", { class: "stack" },
      h("h1", {}, "Treino e avaliação"),
      h("p", {}, "Escolha que modelos treinar e como medir o resultado. O Blub gera o código; execute-o no seu computador ou no Google Colab para ver os números."),
      h("div", { class: "card" }, h("h3", {}, "Modelos a treinar"),
        state.models.length ? state.models.map((m) => h("label", { class: "check", style: "margin-top:.4rem" },
          h("input", { type: "checkbox", checked: m.train, onchange: (e) => { m.train = e.target.checked; scheduleCompile(); } }),
          `${m.name} (${kb.algorithms[m.algorithm].label})`)) : h("p", { class: "muted" }, "Escolha um modelo na etapa anterior.")),
      h("div", { class: "card" }, h("h3", {}, "Métricas"),
        metrics.map(([key, m]) => h("label", { class: "check", style: "margin-top:.4rem" },
          h("input", { type: "checkbox", checked: state.metrics.includes(key), onchange: (e) => {
            state.metrics = e.target.checked ? [...state.metrics, key] : state.metrics.filter((x) => x !== key);
            scheduleCompile(); } }),
          h("span", {}, m.label, h("br"), h("span", { class: "field-help" }, m.help))))),
      h("p", { class: "js-status muted" }),
      pager(true, true));
  }

  /* ---- etapa 6: exportar ---------------------------------------------- */
  function viewExport() {
    const get = (key) => state.result && state.result[key];
    return h("div", { class: "stack" },
      h("h1", {}, "Exportar"),
      h("p", { class: "js-status muted" }),
      h("div", { class: "card" }, h("h3", {}, "Python"),
        h("p", { class: "muted" }, "Um script .py que pode executar no seu computador (precisa de pandas e scikit-learn; as redes neurais precisam também de TensorFlow)."),
        h("button", { type: "button", class: "btn needs-ok", onclick: () => download(baseName() + ".py", get("python"), "text/x-python") }, "Baixar .py")),
      h("div", { class: "card" }, h("h3", {}, "Google Colab"),
        h("p", { class: "muted" }, "Um notebook .ipynb com explicações em cada passo. No Colab, escolha Ficheiro > Carregar notebook e carregue o seu CSV quando a primeira célula pedir."),
        h("button", { type: "button", class: "btn needs-ok", onclick: () => download(baseName() + ".ipynb", get("notebook"), "application/x-ipynb+json") }, "Baixar notebook (.ipynb)")),
      h("div", { class: "card" }, h("h3", {}, "Projeto Blub"),
        h("p", { class: "muted" }, "O programa gerado pelos seus cliques, para guardar ou usar na linha de comandos (python blub.py ficheiro.blub)."),
        h("button", { type: "button", class: "btn btn-quiet needs-ok", onclick: () => download(baseName() + ".blub", get("source"), "text/plain") }, "Baixar .blub")),
      pager(true, false));
  }

  const VIEWS = { aprender: viewLearn, dados: viewData, pre: viewPre, modelo: viewModel, avaliar: viewEval, exportar: viewExport };

  /* ---- arranque ------------------------------------------------------- */
  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    $("#theme-toggle").textContent = t === "dark" ? "Tema claro" : "Tema escuro";
    try { localStorage.setItem("blub-theme", t); } catch (e) { /* sem armazenamento */ }
  }

  async function init() {
    let saved = null;
    try { saved = localStorage.getItem("blub-theme"); } catch (e) { /* ignora */ }
    applyTheme(saved || document.documentElement.dataset.theme || "light");
    $("#theme-toggle").addEventListener("click", () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
    state.kb = await api("/api/knowledge");
    await render();
  }

  init().catch((e) => { $("#main").textContent = "Não foi possível iniciar a IDE: " + e.message; });
})();
