import { RoomViewer } from "/static/viewer.js";

const $ = (id) => document.getElementById(id);
const state = { chatKey: null, roomId: null, room: null, token: localStorage.getItem("roomfit_token") || "", view: "3d" };

state.chatKey = localStorage.getItem("roomfit_chat");
if (!state.chatKey) {
  state.chatKey = crypto.randomUUID().replace(/-/g, "").slice(0, 20);
  localStorage.setItem("roomfit_chat", state.chatKey);
}

let viewer = null;
try { viewer = new RoomViewer($("viewer3d")); } catch (e) { console.warn("3D viewer unavailable", e); }

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (state.token) headers["X-RoomFit-Token"] = state.token;
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401) { await askToken(); return api(path, opts); }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.headers.get("content-type")?.includes("json") ? res.json() : res;
}

function askToken() {
  return new Promise((resolve) => {
    const d = $("tokenDialog");
    d.showModal();
    d.addEventListener("close", () => {
      state.token = $("tokenInput").value.trim();
      localStorage.setItem("roomfit_token", state.token);
      resolve();
    }, { once: true });
  });
}

// ---------------------------------------------------------------- room

async function loadRooms(selectId) {
  const rooms = await api("/api/rooms");
  const sel = $("roomSelect");
  sel.innerHTML = "";
  if (!rooms.length) {
    sel.innerHTML = "<option>No rooms yet</option>";
    sel.disabled = true;
  } else {
    sel.disabled = false;
    for (const r of rooms) {
      const o = document.createElement("option");
      o.value = r.id;
      o.textContent = `${r.name} (${Math.round(r.width)} x ${Math.round(r.depth)} cm)`;
      sel.appendChild(o);
    }
  }
  const id = selectId || state.roomId || rooms[0]?.id;
  if (id) { sel.value = id; await showRoom(id); }
  else { $("emptyRoom").classList.remove("hidden"); }
}

async function showRoom(id, { activate = true } = {}) {
  const room = await api(`/api/rooms/${id}`);
  state.room = room; state.roomId = id;
  $("emptyRoom").classList.add("hidden");
  $("viewerBanner").classList.add("hidden");
  viewer?.show(room);
  $("planImg").src = withToken(`/api/rooms/${id}/plan.png?v=${Date.now()}`);
  const fixed = room.objects.filter(o => !o.movable).length;
  $("roomMeta").textContent = `${(room.width / 100).toFixed(2)} x ${(room.depth / 100).toFixed(2)} m, ` +
    `${room.objects.length} items (${fixed} fixed), accuracy about +/-${Math.round(room.uncertainty_cm)} cm`;
  if (activate) await api(`/api/rooms/${id}/activate`, { method: "POST", json: { chat_key: state.chatKey } });
}

function withToken(url) {
  return state.token ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(state.token)}` : url;
}

async function showLayout3d(layoutId) {
  const meta = await api(`/api/layouts/${layoutId}`);
  const moved = new Set((meta.fit?.moves || []).map(m => m.object_id));
  viewer?.show(meta.room_after, { newId: "__new__", moved });
  setView("3d");
  const b = $("viewerBanner");
  b.innerHTML = "";
  const span = document.createElement("span");
  span.textContent = `Proposed: ${meta.title}. ${meta.fit?.summary || ""}`;
  const btn = document.createElement("button");
  btn.className = "ghost small"; btn.textContent = "Back to my room";
  btn.onclick = () => { b.classList.add("hidden"); viewer?.show(state.room); };
  b.append(span, btn);
  b.classList.remove("hidden");
}

function setView(v) {
  state.view = v;
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === v));
  $("viewer3d").classList.toggle("hidden", v !== "3d");
  $("planImg").classList.toggle("hidden", v !== "plan");
}
document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => setView(t.dataset.view)));
$("roomSelect").addEventListener("change", (e) => showRoom(e.target.value));

// ---------------------------------------------------------------- scan

const openScan = () => { $("scanForm").classList.remove("hidden"); $("scanForm").scrollIntoView({ behavior: "smooth" }); };
$("openScan").onclick = openScan;
$("openScan2").onclick = openScan;
$("cancelScan").onclick = () => $("scanForm").classList.add("hidden");
$("useSample").onclick = async () => {
  const r = await api("/api/rooms/sample", { method: "POST", json: { chat_key: state.chatKey } });
  await loadRooms(r.id);
};
$("scanFiles").addEventListener("change", (e) => {
  const files = [...e.target.files];
  $("dropText").textContent = files.length ? files.map(f => f.name).join(", ") : "Choose a video of your room";
});

$("scanForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = $("scanFiles").files;
  if (!files.length) return;
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  fd.append("hint", $("scanHint").value);
  fd.append("name", $("scanName").value);
  fd.append("chat_key", state.chatKey);
  $("scanBtn").disabled = true;
  const status = $("scanStatus");
  status.innerHTML = `Uploading...<div class="bar"><i></i></div>`;
  try {
    const { job_id } = await api("/api/scan", { method: "POST", body: fd });
    while (true) {
      await new Promise(r => setTimeout(r, 2500));
      const j = await api(`/api/jobs/${job_id}`);
      if (j.state === "done") {
        status.textContent = j.message;
        $("scanForm").classList.add("hidden");
        await loadRooms(j.room_id);
        addMsg("bot", `${j.message} Have a look at the 3D model, and tell me if anything is off (e.g. "the room is 3.2 m wide" or "the wardrobe is built in"). What would you like to buy?`);
        break;
      }
      if (j.state === "error") { status.textContent = j.message; break; }
      status.innerHTML = `${escapeHtml(j.message || j.state)}<div class="bar"><i></i></div>`;
    }
  } catch (err) {
    status.textContent = `Upload failed: ${err.message}`;
  } finally {
    $("scanBtn").disabled = false;
  }
});

// ---------------------------------------------------------------- chat

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function linkify(text) {
  return escapeHtml(text).replace(/(https?:\/\/[^\s)]+)/g, '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>');
}

function addMsg(role, text, layouts = []) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = linkify(text);
  if (layouts.length) {
    const wrap = document.createElement("div");
    wrap.className = "layouts";
    for (const l of layouts) {
      const card = document.createElement("div");
      card.className = "layout-card";
      const img = document.createElement("img");
      img.src = l.url; img.alt = `Proposed layout for ${l.title}`; img.loading = "lazy";
      img.onclick = () => window.open(l.url, "_blank");
      const foot = document.createElement("div");
      foot.className = "lc-foot";
      const tag = document.createElement("span");
      tag.className = `tag ${l.status === "fits_with_rearrangement" ? "move" : ""}`;
      tag.textContent = l.status === "fits_with_rearrangement" ? "fits if you move things" : "fits as-is";
      const btn = document.createElement("button");
      btn.className = "ghost small"; btn.textContent = "View in 3D";
      btn.onclick = () => showLayout3d(l.id);
      foot.append(tag, btn);
      card.append(img, foot);
      wrap.appendChild(card);
    }
    div.appendChild(wrap);
  }
  $("messages").appendChild(div);
  $("messages").scrollTop = $("messages").scrollHeight;
  return div;
}

async function send(text) {
  text = text.trim();
  if (!text) return;
  addMsg("user", text);
  $("chatInput").value = "";
  $("sendBtn").disabled = true;
  const thinking = addMsg("bot thinking", "Searching deals and checking them against your room...");
  try {
    const r = await api("/api/chat", { method: "POST", json: { chat_key: state.chatKey, message: text } });
    thinking.remove();
    addMsg("bot", r.text || "(no reply)", r.layouts || []);
    if (r.room_id && r.room_id === state.roomId) {
      // The agent may have corrected the room; refresh the model quietly.
      await showRoom(r.room_id, { activate: false });
    }
  } catch (err) {
    thinking.remove();
    addMsg("bot error", `Something went wrong: ${err.message}`);
  } finally {
    $("sendBtn").disabled = false;
  }
}

$("chatForm").addEventListener("submit", (e) => { e.preventDefault(); send($("chatInput").value); });
$("chatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send($("chatInput").value); }
});
$("chips").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") send(e.target.textContent); });

// ---------------------------------------------------------------- boot

(async () => {
  try {
    const h = await (await fetch("/api/health")).json();
    $("status").textContent = `${h.on_sprite ? "Running on a Fly.io Sprite" : "Running locally"} · deals: ${h.product_source}`;
    if (h.auth_required && !state.token) await askToken();
    const chat = await api(`/api/chat/${state.chatKey}`);
    state.roomId = chat.room_id;
    for (const m of chat.history.slice(-10)) addMsg(m.role === "user" ? "user" : "bot", m.content);
    await loadRooms(chat.room_id);
  } catch (err) {
    $("status").textContent = `Error: ${err.message}`;
  }
})();
