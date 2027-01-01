import { Maquette } from "/static/scene.js";

const $ = (id) => document.getElementById(id);
// Who you are is a private, HttpOnly cookie the server sets; this page never sees it.
const linkCode = new URLSearchParams(location.search).get("code");
if (linkCode) {
  localStorage.setItem("roomfit_token", linkCode.trim());
  history.replaceState(null, "", location.pathname + location.hash);
}
const state = {
  token: localStorage.getItem("roomfit_token") || "",
  room: null,
  rooms: [],
  shown: null,  // layout id currently placed in the model
};

const model = new Maquette($("stage"), $("labels"), $("hoverTip"));

// Tell the 3D view which parts of the screen are covered, so the room centres in what's left.
function updateInsets() {
  const narrow = matchMedia("(max-width: 900px)").matches;
  const agent = $("agent").getBoundingClientRect();
  const hero = !$("hero").hidden;
  const ins = { top: 64, left: 0, right: 0, bottom: 0 };
  if (narrow) {
    ins.bottom = Math.max(innerHeight - agent.top, 0);
    if (hero) ins.top = Math.min(innerHeight * .5, $("hero").getBoundingClientRect().bottom);
  } else {
    ins.right = innerWidth - agent.left + 10;
    if (hero) ins.left = Math.min(innerWidth * .46, 660);
    else { ins.bottom = 110; ins.left = 140; }
  }
  model.setInsets(ins);
}
addEventListener("resize", updateInsets);
$("agent").addEventListener("transitionend", updateInsets);

// ------------------------------------------------------------------ api

// The server may be waking up after a quiet spell. Meanwhile the host can answer with
// an empty body or a 502/503 for a few seconds, so wait and try again.
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const WAKE_TRIES = 8;

function wakingNotice(on) {
  let n = $("waking");
  if (on && !n) {
    n = el("div", "msg-note", "Waking up the workshop. This takes a few seconds after a quiet spell.");
    n.id = "waking";
    $("thread").append(n);
  } else if (!on && n) n.remove();
}

async function api(path, opts = {}, attempt = 0) {
  const headers = { ...(opts.headers || {}) };
  if (state.token) headers["X-RoomFit-Token"] = state.token;
  const init = { credentials: "same-origin", ...opts, headers };
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; init.body = JSON.stringify(opts.json); }
  // A waking server takes a few seconds to answer the first read: say so instead of looking stuck.
  // (Chats and pictures are slow by nature and show their own progress.)
  const isRead = !opts.method || opts.method === "GET";
  const slow = isRead ? setTimeout(() => wakingNotice(true), 1500) : null;
  let res, text = "";
  try {
    res = await fetch(path, init);
    text = await res.text();
  } catch (err) {
    res = null; // network blip
  } finally {
    clearTimeout(slow);
  }
  const waking = !res || [502, 503, 504].includes(res.status) || (res.ok && !text.trim());
  // Only safe to repeat reads; a POST may already have run.
  const canRetry = !opts.method || opts.method === "GET";
  if (waking && canRetry && attempt < WAKE_TRIES) {
    wakingNotice(true);
    await sleep(Math.min(1000 * 2 ** attempt, 5000));
    return api(path, opts, attempt + 1);
  }
  wakingNotice(false);
  if (!res) throw new Error("Couldn't reach RoomFit. Check your connection and reload.");
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { /* not json */ }
  if (!res.ok) throw new Error(data?.detail || `${res.status} ${res.statusText}`);
  if (data === null && waking) throw new Error("RoomFit is still waking up. Reload in a few seconds.");
  return data;
}

// An access code lifts the per-visitor limits (for hackathon judges). Optional.
function askCode() {
  return new Promise((resolve) => {
    const d = $("tokenDialog");
    $("tokenInput").value = "";
    d.showModal();
    d.addEventListener("close", async () => {
      const code = $("tokenInput").value.trim();
      if (d.returnValue !== "ok" || !code) return resolve(false);
      state.token = code;
      localStorage.setItem("roomfit_token", code);
      const a = await api("/api/allowance");
      if (a.tier !== "code") {
        state.token = "";
        localStorage.removeItem("roomfit_token");
      }
      resolve(a.tier === "code");
    }, { once: true });
  });
}

function pausedNote(text, tier) {
  const box = el("div", "msg-note", text);
  if (tier === "public") {
    const b = el("button", "btn-link", "Enter an access code");
    b.type = "button";
    b.addEventListener("click", async () => {
      const ok = await askCode();
      box.replaceChildren(ok ? "Code accepted. Ask again and I'll carry on." : "That code didn't work. Check it and try again.");
    });
    box.append(" ", b);
  }
  return box;
}

const withToken = (url) => (state.token ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(state.token)}` : url);

// ------------------------------------------------------------------ rooms

async function loadRooms(selectId, { intro = false } = {}) {
  state.rooms = await api("/api/rooms");
  // Open the room asked for, else the current one, else your most recent own room.
  const id = selectId || state.room?.id || state.rooms.find((r) => !r.shared)?.id;
  if (!id) return showHero();
  await showRoom(id, { intro });
}

// ---- room picker: a listbox styled like the rest of the workbench
const metres = (r) => `${(r.width / 100).toFixed(2)} x ${(r.depth / 100).toFixed(2)} m`;

function renderRoomMenu() {
  const box = $("roomOptions");
  box.innerHTML = "";
  const mine = state.rooms.filter((r) => !r.shared), shared = state.rooms.filter((r) => r.shared);
  const section = (title, list, note) => {
    if (!list.length) return;
    box.append(el("h6", null, title));
    for (const r of list) {
      const o = el("div", "room-option");
      o.setAttribute("role", "option");
      o.id = `room-opt-${r.id}`;
      o.dataset.id = r.id;
      o.setAttribute("aria-selected", String(r.id === state.room?.id));
      o.append(el("b", null, r.name), el("span", "dims", metres(r)), el("small", null, note(r)));
      o.addEventListener("click", () => pickRoom(r.id));
      box.append(o);
    }
  };
  section("Your rooms", mine, (r) => `${r.objects} pieces. Only you can see it.`);
  section("Shared", shared, () => "Sample room everyone can try");
}

function openRoomMenu() {
  renderRoomMenu();
  $("roomMenu").hidden = false;
  $("roomButton").setAttribute("aria-expanded", "true");
  const current = document.querySelector('.room-option[aria-selected="true"]') || document.querySelector(".room-option");
  setActive(current);
  $("roomOptions").focus();
}

function closeRoomMenu(refocus = true) {
  if ($("roomMenu").hidden) return;
  $("roomMenu").hidden = true;
  $("roomButton").setAttribute("aria-expanded", "false");
  if (refocus) $("roomButton").focus();
}

function setActive(node) {
  document.querySelectorAll(".room-option.active").forEach((n) => n.classList.remove("active"));
  if (!node) return;
  node.classList.add("active");
  $("roomOptions").setAttribute("aria-activedescendant", node.id);
  node.scrollIntoView({ block: "nearest" });
}

async function pickRoom(id) {
  closeRoomMenu();
  if (id !== state.room?.id) await showRoom(id, { intro: true });
}

$("roomButton").addEventListener("click", () => ($("roomMenu").hidden ? openRoomMenu() : closeRoomMenu()));
$("roomOptions").addEventListener("keydown", (e) => {
  const opts = [...document.querySelectorAll(".room-option")];
  const i = opts.indexOf(document.querySelector(".room-option.active"));
  if (e.key === "ArrowDown") { e.preventDefault(); setActive(opts[Math.min(i + 1, opts.length - 1)]); }
  else if (e.key === "ArrowUp") { e.preventDefault(); setActive(opts[Math.max(i - 1, 0)]); }
  else if (e.key === "Home") { e.preventDefault(); setActive(opts[0]); }
  else if (e.key === "End") { e.preventDefault(); setActive(opts[opts.length - 1]); }
  else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); if (opts[i]) pickRoom(opts[i].dataset.id); }
  else if (e.key === "Escape" || e.key === "Tab") { closeRoomMenu(e.key === "Escape"); }
});
document.addEventListener("pointerdown", (e) => {
  if (!$("roomSwitch").contains(e.target)) closeRoomMenu(false);
});
$("menuScan").addEventListener("click", () => { closeRoomMenu(false); openScan(); });

async function showRoom(id, { intro = false, activate = true } = {}) {
  const room = await api(`/api/rooms/${id}`);
  const switched = state.room?.id !== room.id;
  state.room = room;
  if (switched) await loadThread(room.id);  // each room has its own conversation
  $("hero").hidden = true;
  $("scrim").hidden = true;
  updateInsets();
  $("barRoom").hidden = false;
  $("ticket").hidden = false;
  closeProposal(true);
  model.setRoom(room, { intro });
  $("ticketName").textContent = room.name;
  $("roomButtonLabel").textContent = room.name;
  $("ticketDims").textContent = `${(room.width / 100).toFixed(2)} x ${(room.depth / 100).toFixed(2)} m`;
  const fixed = room.objects.filter((o) => !o.movable).length;
  $("ticketMeta").textContent =
    `Ceiling ${(room.height / 100).toFixed(2)} m. ${room.objects.length} pieces, ${fixed} built in. ` +
    (room.id === "sample"
      ? "Shared sample room. Ask me to change it and you'll get your own private copy."
      : `Measured to about ${Math.round(room.uncertainty_cm)} cm. Only you can see this room.`);
  $("ticketFix").hidden = $("ticketDelete").hidden = room.id === "sample";
  endEdit();
  if (activate) await api(`/api/rooms/${id}/activate`, { method: "POST" });
}

// ---- fixing a scan by hand: drag, rotate, remove, flip, then save
function endEdit() {
  model.stopEdit();
  $("editTools").hidden = true;
  $("ticketActions").hidden = false;
  $("legend").hidden = false;
}

$("ticketFix").addEventListener("click", () => {
  if (!state.room || state.room.id === "sample") return;
  closeProposal(true);
  $("editTools").hidden = false;
  $("ticketActions").hidden = true;
  $("legend").hidden = true;
  document.querySelectorAll(".views button").forEach((x) => x.setAttribute("aria-checked", String(x.dataset.view === "plan")));
  model.startEdit((obj) => {
    $("editRotate").disabled = $("editRemove").disabled = !obj;
    $("editHelp").textContent = obj
      ? `${obj.name}: drag it, or rotate or remove it.`
      : "Drag pieces to where they really are. Click one to rotate or remove it.";
  });
});
$("editFlip").addEventListener("click", () => model.flipRoom());
$("editRotate").addEventListener("click", () => model.rotateSelected());
$("editRemove").addEventListener("click", () => model.removeSelected());
$("editCancel").addEventListener("click", () => showRoom(state.room.id, { activate: false }));
$("editSave").addEventListener("click", async () => {
  const btn = $("editSave");
  btn.disabled = true;
  try {
    await api(`/api/rooms/${state.room.id}`, { method: "PUT", json: model.data });
    await showRoom(state.room.id, { activate: false });
  } catch (err) {
    $("editHelp").textContent = `Couldn't save: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// ---- deleting a room you scanned
$("ticketDelete").addEventListener("click", () => {
  if (!state.room || state.room.id === "sample") return;
  const d = $("deleteDialog");
  $("deleteName").textContent = state.room.name;
  d.showModal();
  d.addEventListener("close", async () => {
    if (d.returnValue !== "ok") return;
    const id = state.room.id;
    try {
      await api(`/api/rooms/${id}`, { method: "DELETE" });
    } catch (err) {
      $("thread").append(el("div", "msg-error", `Couldn't delete that room: ${err.message}`));
      return;
    }
    closeProposal(true);
    state.room = null;
    await loadRooms();
    if (!state.room) loadThread(null);
  }, { once: true });
});

async function showHero() {
  $("hero").hidden = false;
  $("scrim").hidden = false;
  updateInsets();
  $("barRoom").hidden = true;
  $("ticket").hidden = true;
  try {
    const preview = await (await fetch("/api/sample-preview")).json();
    model.setRoom(preview, { intro: true, spin: true });
  } catch { /* the headline still works without the backdrop */ }
}

document.querySelectorAll(".views button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".views button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
  model.setView(b.dataset.view);
}));

async function useSample() {
  await loadRooms("sample", { intro: true });
  $("ask").focus();
}
$("heroSample").addEventListener("click", useSample);

// ------------------------------------------------------------------ proposals

async function placeLayout(layoutId, card) {
  const meta = await api(`/api/layouts/${layoutId}`);
  if (meta.room_id && meta.room_id !== state.room?.id) {
    // The layout is for another of your rooms: go there first.
    await loadRooms(meta.room_id);
  }
  state.shown = layoutId;
  model.showProposal(meta);
  document.querySelectorAll(".tag").forEach((t) => t.classList.toggle("is-shown",
    t.dataset.layout === layoutId || Boolean(t.querySelector(`.opt[data-layout="${layoutId}"]`))));
  document.querySelectorAll(".opt").forEach((o) => o.classList.toggle("is-shown", o.dataset.layout === layoutId));
  const price = card?.price != null ? `${money(card.price, card.currency)}, ` : "";
  $("proposalTitle").textContent = meta.room_name && state.rooms.length > 2 ? `${meta.title} in ${meta.room_name}` : meta.title;
  $("proposalText").textContent = `${price}${sentence(meta.fit?.summary || "")}`;
  const link = $("proposalLink");
  link.hidden = !card?.url;
  if (card?.url) {
    link.href = card.url;
    link.textContent = card.link === "listing" ? "Open the listing" : "View deal";
  }
  $("proposal").hidden = false;
}

function closeProposal(silent = false) {
  state.shown = null;
  $("proposal").hidden = true;
  document.querySelectorAll(".tag.is-shown").forEach((t) => t.classList.remove("is-shown"));
  model.clearProposal(silent);
}
$("proposalClose").addEventListener("click", () => closeProposal());

// ------------------------------------------------------------------ chat

const GROUPS = [
  ["fits", "Fits as it is"],
  ["move", "Fits if you move something"],
  ["over", "Fits, but over your budget"],
  ["no", "Doesn't fit"],
  ["unknown", "Can't check the fit"],
];

function verdict(card) {
  const s = card.fit?.status;
  if (s === "does_not_fit") return "no";
  if (s !== "fits" && s !== "fits_with_rearrangement") return "unknown";
  if (card.budget_status === "slightly_over_budget") return "over";
  return s === "fits" ? "fits" : "move";
}

function money(v, cur = "USD") {
  try { return new Intl.NumberFormat("en-US", { style: "currency", currency: cur || "USD" }).format(v); }
  catch { return `${cur} ${v}`; }
}
const sentence = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1).replace(/\s*\.$/, "") + "." : "");

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function tagFor(card) {
  const v = verdict(card);
  const t = el("article", `tag v-${v}`);
  if (card.fit?.layout_id) t.dataset.layout = card.fit.layout_id;
  t.append(el("h5", "tag-title", card.title));
  if (card.retailer) t.append(el("p", "tag-shop", card.retailer));
  if (card.price != null) {
    const p = el("div", "tag-price");
    p.append(el("span", "now", money(card.price, card.currency)));
    if (card.original_price && card.original_price > card.price) {
      p.append(el("s", null, money(card.original_price, card.currency)));
      if (card.discount_pct) p.append(el("span", "off", `${card.discount_pct}% off`));
    }
    t.append(p);
  }
  if (card.dimensions && !card.dimensions.includes("not listed")) t.append(el("p", "tag-size", card.dimensions.replace(/\s*\(.*\)$/, "")));
  const fit = card.fit || {};
  let line = fit.summary || "";
  if (v === "no" && fit.reasons?.length) line = fit.reasons.join(". ");
  if (fit.other_rooms?.length && fit.room_name) t.append(el("p", "tag-room", fit.room_name));
  t.append(el("p", "tag-verdict", sentence(line.replace(/^Does not fit:\s*/i, ""))));
  if (v === "over") t.append(el("p", "tag-budget", sentence(card.budget.replace("OVER", "over"))));
  for (const w of fit.warnings || []) t.append(el("p", "tag-warn", sentence(w)));
  if (fit.other_rooms?.length) {
    // How it does in the owner's other rooms
    const box = el("div", "tag-options");
    box.append(el("p", "tag-options-title", "Your other rooms"));
    for (const r of fit.other_rooms) {
      const ok = r.status !== "does_not_fit";
      const b = el(ok && r.layout_id ? "button" : "div", `opt${ok ? "" : " opt-no"}`);
      if (b.tagName === "BUTTON") {
        b.type = "button";
        b.dataset.layout = r.layout_id;
        b.addEventListener("click", () => placeLayout(r.layout_id, card));
      }
      const verdictText = ok ? sentence((r.summary || "").replace(/^Fits\s+/, "")) : "Doesn't fit here.";
      b.append(el("b", null, r.room_name), el("span", null, verdictText));
      box.append(b);
    }
    t.append(box);
  }
  const others = (fit.options || []).filter((o) => o.layout_id);
  if (others.length) {
    // Other sensible ways to place it, e.g. a TV on furniture or on a stand you'd add
    const box = el("div", "tag-options");
    box.append(el("p", "tag-options-title", "Other ways to place it"));
    for (const o of others) {
      const b = el("button", "opt");
      b.type = "button";
      b.dataset.layout = o.layout_id;
      b.append(el("b", null, o.label || "Another spot"),
               el("span", null, sentence((o.summary || "").replace(/^Fits\s+/, ""))));
      b.addEventListener("click", () => placeLayout(o.layout_id, card));
      box.append(b);
    }
    t.append(box);
  }
  const actions = el("div", "tag-actions");
  if (fit.layout_id) {
    const b = el("button", "btn btn-tape", "Show in room");
    b.type = "button";
    b.addEventListener("click", () => placeLayout(fit.layout_id, card));
    actions.append(b);
  }
  if (fit.layout_id && card.scanned) {
    const b = el("button", "btn btn-quiet", "See it in my room");
    b.type = "button";
    b.addEventListener("click", () => showPhoto(fit.layout_id, card));
    actions.append(b);
  }
  if (card.url) {
    const listing = card.link === "listing";
    const a = el("a", "btn btn-quiet", listing ? "Open the listing" : "View deal");
    a.href = card.url; a.target = "_blank"; a.rel = "noopener noreferrer";
    actions.append(a);
  }
  if (actions.children.length) t.append(actions);
  if (card.link === "listing") {
    t.append(el("p", "tag-note", `This link opens the ${card.retailer || "store"} page where I found it, not the product's own page.`));
  }
  return t;
}

// ---- a picture of the deal in your real room, made from a frame of your scan video
// The widest view first; "Show another angle" paints the same item into another part of the video.
let photoState = null;

async function showPhoto(layoutId, card) {
  photoState = { layoutId, card, made: [], more: false, view: 0 };
  $("photoTitle").textContent = card.title;
  $("photoAngles").replaceChildren();
  if (!$("photoDialog").open) $("photoDialog").showModal();
  await photoView(0);
}

async function photoView(view) {
  const st = photoState;
  const fresh = !st.made.includes(view);
  $("photoMsg").className = "photo-msg";
  if (fresh) {
    $("photoImg").hidden = true;
    $("photoWorking").hidden = false;
    $("photoMsg").textContent = view === 0
      ? "Finding the widest view of that spot in your video, then painting it in. This takes about half a minute."
      : "Painting the same piece into another part of your video. This takes about half a minute.";
    $("photoAngles").querySelectorAll("button").forEach((b) => { b.disabled = true; });
  }
  try {
    const r = await api(`/api/layouts/${st.layoutId}/photo?view=${view}`, { method: "POST" });
    if (photoState !== st) return;  // closed or reopened for another deal meanwhile
    if (r.error) {
      $("photoMsg").className = "photo-msg is-error";
      $("photoMsg").textContent = r.error;
      return;
    }
    Object.assign(st, { made: r.made, more: r.more, view });
    const img = $("photoImg");
    img.onload = () => {
      img.hidden = false;
      $("photoMsg").textContent = "An image model painted this into a frame of your video, so it shows the look, not exact measurements. The fit check is what's measured.";
    };
    img.alt = `${st.card.title} pictured in your room, view ${view + 1}`;
    img.src = r.url;
  } catch (err) {
    $("photoMsg").className = "photo-msg is-error";
    $("photoMsg").textContent = `That didn't work: ${err.message}`;
  } finally {
    $("photoWorking").hidden = true;
    if (photoState === st) renderAngles();
  }
}

function renderAngles() {
  const st = photoState, box = $("photoAngles");
  box.replaceChildren();
  if (st.made.length > 1) {
    st.made.forEach((v) => {
      const b = el("button", "btn btn-quiet btn-small", `View ${v + 1}`);
      b.type = "button";
      b.setAttribute("aria-pressed", String(v === st.view));
      b.addEventListener("click", () => photoView(v));
      box.append(b);
    });
  }
  if (st.more) {
    const b = el("button", "btn btn-tape btn-small", "Show another angle");
    b.type = "button";
    b.addEventListener("click", () => photoView(Math.max(...st.made) + 1));
    box.append(b);
  }
}
$("photoDialog").addEventListener("close", () => { photoState = null; });
$("photoClose").addEventListener("click", () => $("photoDialog").close());

function renderCards(cards) {
  const wrap = el("div", "results");
  for (const [key, title] of GROUPS) {
    const list = cards.filter((c) => verdict(c) === key);
    if (!list.length) continue;
    const g = el("section", "group");
    const h = el("h4", null, title);
    h.append(el("small", null, String(list.length)));
    const tags = el("div", "tags");
    list.forEach((c) => tags.append(tagFor(c)));
    g.append(h, tags);
    wrap.append(g);
  }
  return wrap;
}

// Show one room's conversation, price tags included.
async function loadThread(roomId) {
  let history = [];
  if (roomId) {
    try { history = (await api(`/api/chat?room_id=${encodeURIComponent(roomId)}`)).history; } catch { /* keep going */ }
  }
  const thread = $("thread");
  [...thread.children].forEach((n) => { if (n.id !== "intro") n.remove(); });
  for (const m of history.slice(-16)) {
    addTurn(m.role === "user" ? "user" : "agent", m.content, { scroll: false });
    if (m.cards?.length) thread.append(renderCards(m.cards));
  }
  $("intro").hidden = history.length > 0;
  thread.scrollTop = thread.scrollHeight;
}

function addTurn(role, text, { scroll = true } = {}) {
  const node = el("div", role === "user" ? "msg-you" : "msg-agent", text);
  $("thread").append(node);
  if (scroll) node.scrollIntoView({ block: "end" });
  return node;
}

async function ask(text) {
  text = text.trim();
  if (!text) return;
  $("intro").hidden = true;
  addTurn("user", text);
  $("ask").value = "";
  autosize();
  $("send").disabled = true;
  const working = el("div", "working");
  const clock = el("time", null, "0 s");
  working.append(el("span", "working-tape"), el("span", null, "Checking this week's deals against your room"), clock);
  $("thread").append(working);
  working.scrollIntoView({ block: "end" });
  const t0 = performance.now();
  const timer = setInterval(() => { clock.textContent = `${Math.round((performance.now() - t0) / 1000)} s`; }, 1000);
  try {
    const r = await api("/api/chat", { method: "POST", json: { message: text, room_id: state.room?.id || null } });
    working.remove();
    if (r.paused) {
      $("thread").append(pausedNote(r.text, r.tier));
      return;
    }
    const reply = addTurn("agent", r.text || "Done.");
    if (r.cards?.length) {
      const res = renderCards(r.cards);
      $("thread").append(res);
    }
    if (r.room_id && r.room_id !== state.room?.id) {
      // Editing the shared sample gives you your own copy; switch to it.
      await loadRooms(r.room_id);
    } else if (r.room_id) {
      const fresh = await api(`/api/rooms/${r.room_id}`);
      if (JSON.stringify(fresh.objects) !== JSON.stringify(state.room.objects) || fresh.width !== state.room.width) {
        await showRoom(r.room_id, { activate: false });
      }
    }
    // Put the agent's top pick straight into the room.
    const first = r.layouts?.[0];
    if (first) {
      const card = (r.cards || []).find((c) => c.fit?.layout_id === first.id);
      await placeLayout(first.id, card);
    }
    reply.scrollIntoView({ block: "start" });
  } catch (err) {
    working.remove();
    $("thread").append(el("div", "msg-error", `That didn't work: ${err.message}`));
  } finally {
    clearInterval(timer);
    $("send").disabled = false;
  }
}

function autosize() {
  const a = $("ask");
  a.style.height = "auto";
  a.style.height = `${Math.min(a.scrollHeight, 120)}px`;
}
$("ask").addEventListener("input", autosize);
$("ask").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("ask").value); }
});
$("composer").addEventListener("submit", (e) => { e.preventDefault(); ask($("ask").value); });
$("asks").addEventListener("click", async (e) => {
  if (e.target.tagName !== "BUTTON") return;
  if (!state.room) await useSample();
  ask(e.target.textContent);
});

$("agentHandle").addEventListener("click", () => {
  if (!matchMedia("(max-width: 900px)").matches) return;
  const collapsed = $("agent").classList.toggle("collapsed");
  $("agentHandle").setAttribute("aria-expanded", String(!collapsed));
});

// ------------------------------------------------------------------ scanning

const dialog = $("scanDialog");
function openScan() { resetScan(); dialog.showModal(); }
$("heroScan").addEventListener("click", openScan);
$("ticketScan").addEventListener("click", openScan);
$("scanClose").addEventListener("click", () => dialog.close());

function resetScan() {
  $("scanProgress").hidden = true;
  $("scanGo").disabled = false;
  $("filmstrip").innerHTML = "";
  $("scanMsg").textContent = "";
  document.querySelectorAll("#steps li").forEach((li) => li.className = "");
}

function setFiles(files) {
  if (!files.length) return;
  const f = files[0];
  const v = $("scanPreview");
  if (f.type.startsWith("video/")) {
    v.src = URL.createObjectURL(f);
    v.hidden = false;
    v.play().catch(() => {});
  } else {
    v.hidden = true;
  }
  $("dropCopy").textContent = files.length > 1 ? `${files.length} files` : f.name;
}
$("scanFiles").addEventListener("change", (e) => setFiles([...e.target.files]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
drop.addEventListener("drop", (e) => {
  const dt = new DataTransfer();
  [...e.dataTransfer.files].forEach((f) => dt.items.add(f));
  $("scanFiles").files = dt.files;
  setFiles([...dt.files]);
});

function step(name) {
  const order = ["upload", "extracting", "reconstructing", "done"];
  const i = order.indexOf(name);
  document.querySelectorAll("#steps li").forEach((li, k) => {
    li.className = k < i || name === "done" ? "done" : k === i ? "now" : "";
  });
}

$("scanForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = $("scanFiles").files;
  if (!files.length) { $("dropCopy").textContent = "Choose a video of your room first"; return; }
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  fd.append("hint", $("scanHint").value);
  fd.append("layout", $("scanLayout").value);
  fd.append("name", $("scanName").value);
  $("scanGo").disabled = true;
  $("scanProgress").hidden = false;
  step("upload");
  $("scanMsg").textContent = "Uploading your video";
  try {
    const { job_id } = await api("/api/scan", { method: "POST", body: fd });
    let shown = 0;
    for (;;) {
      await new Promise((r) => setTimeout(r, 2000));
      const j = await api(`/api/jobs/${job_id}`);
      if (j.state === "error") { $("scanMsg").textContent = j.paused ? j.message : `${j.message} Try a slower, steadier video.`; $("scanGo").disabled = false; return; }
      step(j.state === "queued" ? "extracting" : j.state);
      $("scanMsg").textContent = j.message || "";
      for (; shown < (j.frames || 0); shown++) {
        const img = el("img");
        img.src = withToken(`/api/jobs/${job_id}/frames/${shown}.jpg`);
        img.alt = `Frame ${shown + 1} picked from your video`;
        $("filmstrip").append(img);
      }
      if (j.state === "done") {
        await new Promise((r) => setTimeout(r, 900));
        dialog.close();
        await loadRooms(j.room_id, { intro: true });
        if (j.warning) $("thread").append(el("div", "msg-error", j.warning));
        return;
      }
    }
  } catch (err) {
    $("scanMsg").textContent = err.message.includes("budget") || err.message.includes("share") ? err.message : `Upload failed: ${err.message}`;
    $("scanGo").disabled = false;
  }
});

// ------------------------------------------------------------------ boot

(async () => {
  try {
    const engine = await model.init();
    updateInsets();
    $("engine").textContent = `Rendered with ${engine}`;
  } catch (err) {
    console.error(err);
    const f = el("div", "fallback", "Your browser couldn't start the 3D view. The agent still works on the right.");
    document.body.prepend(f);
  }
  try {
    const chat = await api("/api/chat");
    await loadRooms(chat.room_id, { intro: true });
  } catch (err) {
    $("thread").append(el("div", "msg-error", `Couldn't load RoomFit: ${err.message}`));
  }
})();
