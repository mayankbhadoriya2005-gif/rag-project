const $ = (s) => document.querySelector(s);
const REASONS = {
  low_confidence: "Low retrieval confidence",
  sensitive_topic: "Sensitive topic",
  insufficient_context: "Documents may not contain the answer",
};
let sessionId = null;
let pollTimer = null;

async function api(path, opts = {}) {
  const res = await fetch("/api" + path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.json();
}
const post = (path, data) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

// small DOM helper: text is always inserted as text nodes (no HTML injection)
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  kids.flat().filter((c) => c != null && c !== false).forEach((c) => n.append(c));
  return n;
}
const reasonChips = (reason) =>
  el("div", { class: "chips" }, (reason || "").split(",").filter(Boolean).map((r) => el("span", { class: "chip" }, REASONS[r] || r)));

// ---------- sidebar ----------
async function loadSessions() {
  const rows = await api("/sessions");
  $("#sessions").replaceChildren(...rows.map((s) =>
    el("li", {}, el("button", { title: s.title, "aria-current": String(s.id === sessionId), onclick: () => openSession(s.id) }, s.title))));
}
async function loadDocs() {
  const rows = await api("/documents");
  $("#docs").replaceChildren(...rows.map((d) => el("li", { title: d.filename },
    el("span", { class: "doc-name" }, d.filename),
    el("button", { class: "doc-del", title: `Delete ${d.filename}`, "aria-label": `Delete ${d.filename}`, onclick: () => deleteDoc(d) }, "×"))));
}
async function deleteDoc(d) {
  if (!confirm(`Delete "${d.filename}"? It will no longer be used to answer questions.`)) return;
  $("#uploadMsg").textContent = `Deleting ${d.filename}…`;
  try {
    await api(`/documents/${d.id}`, { method: "DELETE" });
    $("#uploadMsg").textContent = `Deleted ${d.filename}.`;
  } catch (err) {
    $("#uploadMsg").textContent = err.message;
  }
  loadDocs();
}
$("#file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("#uploadMsg").textContent = `Indexing ${file.name}…`;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await api("/documents", { method: "POST", body: fd });
    $("#uploadMsg").textContent = `Added ${r.filename} (${r.chunks} chunks).`;
    loadDocs();
  } catch (err) {
    $("#uploadMsg").textContent = err.message;
  }
  e.target.value = "";
});
$("#newChat").onclick = () => { sessionId = null; stopPolling(); renderMessages([]); loadSessions(); setBusy(false); showTab("chat"); };

// ---------- chat ----------
function renderMessages(msgs, pendingReason) {
  const box = $("#messages");
  const nodes = msgs.map((m) => {
    if (m.role === "user") return el("div", { class: "msg user" }, m.content);
    const hasSources = m.sources && m.sources.length;
    return el("div", { class: "msg assistant" }, m.content,
      m.reviewed && el("span", { class: "meta" }, "Checked by a reviewer"),
      hasSources && el("details", { class: "sources" }, el("summary", {}, `${m.sources.length} sources`),
        m.sources.map((s) => el("p", {}, `${s.source}${s.page ? `, page ${s.page}` : ""} (match ${Math.round(s.score * 100)}%)`))));
  });
  if (pendingReason != null) {
    nodes.push(el("div", { class: "msg pending" }, "A reviewer is checking this answer before it is shown. This page updates when they finish."));
  }
  if (!nodes.length) nodes.push(el("div", { class: "empty" }, "Upload a document, then ask a question about it."));
  box.replaceChildren(...nodes);
  box.scrollTop = box.scrollHeight;
}
function setBusy(busy, placeholder) {
  $("#input").disabled = busy; $("#send").disabled = busy;
  $("#input").placeholder = placeholder || "Ask about your documents";
}
async function openSession(id) {
  sessionId = id; stopPolling(); showTab("chat");
  await refreshChat(); loadSessions();
}
async function refreshChat() {
  if (!sessionId) return renderMessages([]);
  const [msgs, st] = await Promise.all([api(`/sessions/${sessionId}/messages`), api(`/chat/${sessionId}/status`)]);
  const pending = st.status === "pending_review";
  renderMessages(msgs, pending ? st.reason : undefined);
  setBusy(pending, pending ? "Waiting for a reviewer…" : "");
  if (pending) startPolling();
}
function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    if (!sessionId) return stopPolling();
    const st = await api(`/chat/${sessionId}/status`).catch(() => null);
    if (st && st.status === "completed") { stopPolling(); refreshChat(); }
  }, 3000);
}
function stopPolling() { clearInterval(pollTimer); pollTimer = null; }

$("#chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#input").value.trim();
  if (!text) return;
  $("#input").value = ""; autoGrow();
  setBusy(true, "Thinking…");
  const box = $("#messages");
  box.querySelector(".empty")?.remove();
  box.append(el("div", { class: "msg user" }, text));
  box.scrollTop = box.scrollHeight;
  try {
    const r = await post("/chat", { message: text, session_id: sessionId });
    sessionId = r.session_id;
    await refreshChat(); loadSessions();
    if (r.status === "pending_review") refreshBadge();
  } catch (err) {
    box.append(el("div", { class: "msg error" }, err.message));
    setBusy(false);
  }
  if (!$("#input").disabled) $("#input").focus();
});
const autoGrow = () => { const i = $("#input"); i.style.height = "auto"; i.style.height = Math.min(i.scrollHeight, 160) + "px"; };
$("#input").addEventListener("input", autoGrow);
$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chatForm").requestSubmit(); }
});

// ---------- review queue ----------
function showTab(name) {
  const chat = name === "chat";
  $("#chatView").hidden = !chat; $("#reviewView").hidden = chat;
  $("#tabChat").setAttribute("aria-selected", chat); $("#tabReview").setAttribute("aria-selected", !chat);
  if (!chat) loadReviews();
}
$("#tabChat").onclick = () => showTab("chat");
$("#tabReview").onclick = () => showTab("review");

async function refreshBadge() {
  const rows = await api("/hitl/reviews?status=pending").catch(() => []);
  $("#badge").textContent = rows.length; $("#badge").hidden = rows.length === 0;
  return rows;
}
async function loadReviews() {
  const rows = await refreshBadge();
  const box = $("#reviews");
  if (!rows.length) return box.replaceChildren(el("p", { class: "empty" }, "Nothing to review right now."));
  box.replaceChildren(...rows.map(reviewCard));
}
function reviewCard(r) {
  const answer = el("textarea", { "aria-label": "Draft answer" }); answer.value = r.draft;
  const note = el("input", { type: "text", placeholder: "Optional note" });
  const err = el("p", { class: "hint", role: "alert" });
  const approve = el("button", { class: "btn primary", onclick: () => decide("approve") }, "Approve");
  const edit = el("button", { class: "btn", disabled: "", onclick: () => decide("edit") }, "Send my edit");
  const reject = el("button", { class: "btn danger", onclick: () => decide("reject") }, "Reject");
  answer.addEventListener("input", () => {
    const changed = answer.value.trim() !== r.draft.trim();
    edit.disabled = !changed; approve.disabled = changed;
  });
  async function decide(action) {
    [approve, edit, reject].forEach((b) => (b.disabled = true));
    try {
      await post(`/hitl/${r.id}/decide`, { action, edited_answer: action === "edit" ? answer.value : null, note: note.value || null });
      loadReviews();
    } catch (e) { err.textContent = e.message; [approve, reject].forEach((b) => (b.disabled = false)); }
  }
  return el("article", { class: "review" },
    el("h3", {}, r.question),
    reasonChips(r.reason),
    el("span", {}, `Best source match: ${Math.round(r.confidence * 100)}%`),
    el("label", {}, "Draft answer"), answer,
    el("details", { class: "sources" }, el("summary", {}, `${r.sources.length} retrieved passages`),
      r.sources.map((s) => el("p", {}, `${s.source}${s.page ? `, page ${s.page}` : ""} (${Math.round(s.score * 100)}%): ${s.snippet}…`))),
    el("label", {}, "Note"), note,
    el("div", { class: "actions" }, approve, edit, reject), err);
}

// ---------- init ----------
loadSessions(); loadDocs(); refreshBadge(); renderMessages([]);
setInterval(refreshBadge, 10000);