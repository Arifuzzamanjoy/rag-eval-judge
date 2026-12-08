"use strict";

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null ? "–" : `${(100 * x).toFixed(1)}%`);

const SUGGESTIONS = [
  "How long can I keep a hire car if my car is written off?",
  "Am I covered if I leave my keys in the car?",
  "Is the cost of draining the wrong fuel covered?",
  "What is the number for the motor legal helpline?",
  "Is my electric car's charging cable covered?",
  "What is the customer service email address?",
];

let currentDoc = null;

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".view").forEach((v) =>
      v.classList.toggle("active", v.id === `view-${t.dataset.view}`));
    if (t.dataset.view === "scores") loadScores();
  }));

// ---------------------------------------------------------------- status
async function loadStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    currentDoc = s.documents[0] || null;
    $("#doc-name").textContent = s.documents.length ? s.documents.join(", ") : "No document";
    const pill = $("#mode-pill");
    if (s.llm.active) {
      pill.className = "pill ok";
      pill.textContent = `Llama on · ${s.llm.model.split("-").slice(0, 3).join("-")}`;
      pill.title = s.llm.model;
    } else {
      pill.className = "pill warn";
      pill.textContent = "Local mode";
      pill.title = s.llm.configured
        ? `Llama is configured but unavailable: ${s.llm.reason}. Answers quote the document directly and are checked by the local model.`
        : "No LLM key set. Answers quote the document directly and are checked by the local model.";
    }
  } catch {
    $("#mode-pill").textContent = "offline";
  }
}

function renderSuggestions() {
  const box = $("#suggestions");
  box.innerHTML = "";
  SUGGESTIONS.forEach((q) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.textContent = q;
    b.onclick = () => ask(q);
    box.appendChild(b);
  });
}

// ------------------------------------------------------------------- ask
$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#q").value.trim();
  if (q.length >= 2) ask(q);
});

async function ask(question) {
  $("#empty")?.remove();
  $("#q").value = "";
  const btn = $("#ask-btn");
  btn.disabled = true;

  const node = $("#tpl-turn").content.firstElementChild.cloneNode(true);
  $(".q", node).textContent = question;
  $(".answer-text", node).innerHTML = '<span class="thinking"><i></i><i></i><i></i></span> Reading the document and checking the answer…';
  $(".claims", node).hidden = $(".sources", node).hidden = true;
  $("#thread").appendChild(node);
  node.scrollIntoView({ behavior: "smooth", block: "end" });

  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    renderAnswer(node, data);
  } catch (err) {
    $(".answer-text", node).textContent = `Something went wrong: ${err.message}`;
  } finally {
    btn.disabled = false;
    $("#q").focus();
    node.scrollIntoView({ behavior: "smooth", block: "end" });
  }
}

const BADGE = {
  grounded: ["grounded", "Grounded"],
  "partly grounded": ["partly", "Partly grounded"],
  "not grounded": ["ungrounded", "Not grounded"],
  declined: ["declined", "Declined"],
};

function renderAnswer(node, d) {
  const chk = d.check;
  const [cls, label] = BADGE[chk.label] || ["declined", chk.label];
  const meter = chk.faithfulness == null ? "" :
    `<span class="meter" title="${Math.round(100 * chk.faithfulness)}% of statements backed"><i style="width:${100 * chk.faithfulness}%"></i></span>`;
  $(".verdict", node).innerHTML = `<span class="badge ${cls}">${label}</span>${meter}<span class="sum">${esc(chk.summary)}</span>`;

  // answer with clickable citations
  const html = esc(d.answer).replace(/\[(\d+)\]/g, (m, n) =>
    d.sources[n - 1] ? `<button class="cite" data-n="${n}" title="Page ${d.sources[n - 1].page}">${n}</button>` : m);
  $(".answer-text", node).innerHTML = html;
  node.querySelectorAll(".cite").forEach((b) =>
    b.addEventListener("click", () => showSource(d.sources[b.dataset.n - 1], firstSentence(d.sources[b.dataset.n - 1].text, d.answer))));

  if (d.note) $(".note", node).textContent = d.mode === "extractive"
    ? "Llama isn't available right now, so this answer quotes the document directly." : d.note;

  // claims
  if (chk.claims.length) {
    const ul = $(".claims ul", node);
    chk.claims.forEach((c) => {
      const li = document.createElement("li");
      li.className = c.supported ? "ok" : "no";
      const src = c.source ? d.sources[c.source - 1] : null;
      const parts = [];
      if (c.nli != null) parts.push(`proof checker ${Math.round(100 * c.nli)}%`);
      if (c.llm_verdict) parts.push(`LLM judge: ${c.llm_verdict.replace("_", " ")}${c.anchored === false ? " (quote not found)" : ""}`);
      li.innerHTML = `<span class="mk">${c.supported ? "✔" : "✘"}</span><div>${esc(c.claim)}
        ${c.evidence ? `<div class="ev">“${esc(c.evidence)}” ${src ? `<a data-ev>page ${src.page}</a>` : ""}</div>` : ""}
        <div class="scores">${esc(parts.join(" · "))}</div></div>`;
      if (src) $("a[data-ev]", li)?.addEventListener("click", () => showSource(src, c.evidence));
      ul.appendChild(li);
    });
    $(".claims", node).hidden = false;
    if (chk.label !== "grounded") $(".claims", node).open = true;
  }

  // sources
  const ol = $(".sources ol", node);
  d.sources.forEach((s) => {
    const li = document.createElement("li");
    if (s.cited) li.className = "cited";
    li.innerHTML = `<b>[${s.n}] page ${s.page}</b> · ${esc(s.section || "")}
      ${s.relevance != null ? `<span class="muted"> · relevance ${Math.round(100 * s.relevance)}%</span>` : ""}
      <span class="snip">${esc(s.text.slice(0, 180))}…</span>`;
    li.onclick = () => showSource(s, null);
    ol.appendChild(li);
  });
  $(".sources", node).hidden = !d.sources.length;

  const t = d.timings_ms;
  $(".meta", node).textContent = `${d.mode === "llm" ? "Written by Llama" : "Quoted from the document"} · checked by ${chk.judges.join(" + ") || "—"} · ${(t.total / 1000).toFixed(1)} s`;

  const firstCited = d.sources.find((s) => s.cited);
  if (firstCited) showSource(firstCited, chk.claims.find((c) => c.evidence)?.evidence);
}

function firstSentence(text) {
  return text.split(/(?<=[.!?])\s+/)[0];
}

function showSource(src, quote) {
  if (!src) return;
  $("#viewer-title").textContent = `Page ${src.page}`;
  $("#viewer-sub").textContent = src.section || src.doc;
  const body = $("#viewer-body");
  if (src.doc.toLowerCase().endsWith(".pdf")) {
    const q = quote ? `?q=${encodeURIComponent(quote.replace(/\s*\[\d+\]/g, "").slice(0, 300))}` : "";
    body.innerHTML = `<img alt="Page ${src.page}" src="/api/pages/${encodeURIComponent(src.doc)}/${src.page}.png${q}">`;
  } else {
    body.innerHTML = `<div class="textsrc">${esc(src.text)}</div>`;
  }
}

// ---------------------------------------------------------------- upload
$("#upload").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  toast(`Reading ${f.name}…`, 0);
  const fd = new FormData();
  fd.append("file", f);
  try {
    const r = await fetch("/api/documents", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.status);
    toast(`Ready: ${d.chunks} passages from ${f.name}. Ask away.`);
    await loadStatus();
  } catch (err) {
    toast(`Upload failed: ${err.message}`);
  }
  e.target.value = "";
});

let toastTimer;
function toast(msg, ms = 3500) {
  let t = $(".toast");
  if (!t) { t = document.createElement("div"); t.className = "toast"; document.body.appendChild(t); }
  t.textContent = msg;
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => t.remove(), ms);
}

// ------------------------------------------------------------- scoreboard
let scoresLoaded = false;
async function loadScores() {
  if (scoresLoaded) return;
  const box = $("#scores");
  try {
    const r = await fetch("/api/benchmark");
    if (!r.ok) throw new Error((await r.json()).detail);
    renderScores(box, await r.json());
    scoresLoaded = true;
  } catch (err) {
    box.innerHTML = `<p class="muted">${esc(err.message)}</p>`;
  }
}

function tile(v, l, d) {
  return `<div class="tile"><div class="v">${v}</div><div class="l">${esc(l)}</div><div class="d">${esc(d)}</div></div>`;
}

function renderScores(box, r) {
  const e = r.end_to_end?.summary;
  const ret = r.retrieval;
  const bestRet = ret[ret.length - 1];
  const judges = r.judge.systems;
  const bestJudge = judges.reduce((a, b) => (b.balanced_accuracy > a.balanced_accuracy ? b : a));
  const llm = r.status.llm;

  let h = `<h2>Scoreboard</h2>
    <p class="sub">Measured on ${esc(r.documents.join(", "))} with hand-checked questions and answers. Generated ${esc(r.generated_at)}.</p>`;
  if (llm.configured && !llm.active)
    h += `<div class="banner">These numbers were produced in local mode: the Llama API was unavailable (${esc(llm.reason)}).</div>`;

  h += `<div class="tiles">`;
  if (e) h += tile(pct(e.answer_accuracy), "Answer accuracy", `${e.answerable} real questions: the answer contains every required fact`);
  h += tile(pct(bestRet["hit@3"]), "Right page in top 3", "Search puts a passage from the correct page in the top three");
  h += tile(pct(bestJudge.hallucination_recall), "Hallucinations caught", `by the judge on ${r.judge.unfaithful} deliberately wrong answers`);
  if (e) h += tile(pct(e.refused_out_of_scope), "Refuses to guess", `on ${e.out_of_scope} questions the document can't answer`);
  h += `</div>`;

  h += `<h3>Can the judge be trusted?</h3><p class="sub">Each checker sees ${r.judge.examples} answers that a person labelled as faithful or not. Higher balanced accuracy = better at telling them apart.</p>`;
  h += table(["Checker", "Balanced accuracy", "Hallucinations caught", "Flag precision*", "Cohen's κ"],
    judges.map((j) => [j.system, barCell(j.balanced_accuracy), pct(j.hallucination_recall), pct(j.hallucination_precision), j.cohen_kappa.toFixed(3)]),
    judges.indexOf(bestJudge));
  h += `<p class="muted" style="font-size:12.5px">*precision: of the answers flagged, how many really were wrong.</p>`;

  h += `<h3>Does search find the right page?</h3><p class="sub">Hit@k: the correct page is among the first k passages. MRR rewards ranking it higher.</p>`;
  h += table(["Search method", "Hit@1", "Hit@3", "Hit@5", "MRR", "ms / query"],
    ret.map((x) => [x.system, barCell(x["hit@1"]), pct(x["hit@3"]), pct(x["hit@5"]), x["mrr@5"].toFixed(3), x.ms_per_query]),
    ret.indexOf(ret.reduce((a, b) => (b["mrr@5"] > a["mrr@5"] ? b : a))));

  if (e) {
    h += `<h3>End-to-end answers</h3>`;
    h += table(["Metric", "Result"], [
      ["Answer accuracy (all key facts present)", pct(e.answer_accuracy)],
      ["Correctness vs. reference (NLI)", pct(e.mean_correctness)],
      ["Faithfulness (statements backed by sources)", pct(e.mean_faithfulness)],
      ["Cites the correct page", pct(e.citation_page_hit)],
      ["Out-of-scope questions refused", pct(e.refused_out_of_scope)],
      ["Answerable questions wrongly refused", pct(e.wrongly_refused)],
      ["Latency p50 / p95", `${e.latency_p50_ms} / ${e.latency_p95_ms} ms`],
    ]);
    h += `<h3>Accuracy by topic</h3>`;
    h += table(["Topic", "Accuracy"], Object.entries(e.accuracy_by_category).map(([k, v]) => [k, barCell(v)]));
  }
  box.innerHTML = h;
}

function barCell(v) {
  return `<span class="bar" style="width:${Math.round(80 * v)}px"></span>${pct(v)}`;
}

function table(head, rows, best = -1) {
  return `<table><thead><tr>${head.map((x, i) => `<th class="${i ? "num" : ""}">${esc(x)}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r, ri) => `<tr class="${ri === best ? "best" : ""}">${r.map((c, i) => `<td class="${i ? "num" : ""}">${i ? c : esc(c)}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

// ------------------------------------------------------------------ boot
renderSuggestions();
loadStatus();
