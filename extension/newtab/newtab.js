import {
  bridgeFetch,
  escapeHtml,
  getSettings,
  renderSafeMarkdown,
  saveSettings,
} from "../shared/api.js";

const SPACE_GLOWS = [
  "rgba(79, 139, 255, 0.14)",
  "rgba(245, 141, 84, 0.13)",
  "rgba(52, 211, 153, 0.12)",
  "rgba(167, 139, 250, 0.13)",
];

const els = {
  atmosphere: document.getElementById("atmosphere"),
  spacesNav: document.getElementById("spacesNav"),
  connDot: document.getElementById("connDot"),
  connLabel: document.getElementById("connLabel"),
  addNoteBtn: document.getElementById("addNoteBtn"),
  omnibarForm: document.getElementById("omnibarForm"),
  omniInput: document.getElementById("omniInput"),
  redditSearchBtn: document.getElementById("redditSearchBtn"),
  webSearchBtn: document.getElementById("webSearchBtn"),
  liveTabsStrip: document.getElementById("liveTabsStrip"),
  liveTabsHeading: document.getElementById("liveTabsHeading"),
  liveTabsList: document.getElementById("liveTabsList"),
  synthesizeStripBtn: document.getElementById("synthesizeStripBtn"),
  noticeBar: document.getElementById("noticeBar"),
  memoryBand: document.getElementById("memoryBand"),
  memoryResults: document.getElementById("memoryResults"),
  masonryGrid: document.getElementById("masonryGrid"),
  emptyBoard: document.getElementById("emptyBoard"),
  emptyNoteBtn: document.getElementById("emptyNoteBtn"),
  emptySpaceBtn: document.getElementById("emptySpaceBtn"),
  openPanelBtn: document.getElementById("openPanelBtn"),
  tidyTabsBtn: document.getElementById("tidyTabsBtn"),
  tidyCount: document.getElementById("tidyCount"),
  spaceModal: document.getElementById("spaceModal"),
  spaceNameInput: document.getElementById("spaceNameInput"),
  spaceFolderInput: document.getElementById("spaceFolderInput"),
  saveSpaceBtn: document.getElementById("saveSpaceBtn"),
  noteModal: document.getElementById("noteModal"),
  noteTitleInput: document.getElementById("noteTitleInput"),
  noteBodyInput: document.getElementById("noteBodyInput"),
  saveNoteBtn: document.getElementById("saveNoteBtn"),
  foldModal: document.getElementById("foldModal"),
  foldTabsList: document.getElementById("foldTabsList"),
  foldSpaceSelect: document.getElementById("foldSpaceSelect"),
  foldCloseTabs: document.getElementById("foldCloseTabs"),
  foldCreateCard: document.getElementById("foldCreateCard"),
  foldStartChat: document.getElementById("foldStartChat"),
  foldIndexMem: document.getElementById("foldIndexMem"),
  foldStatusMsg: document.getElementById("foldStatusMsg"),
  runFoldBtn: document.getElementById("runFoldBtn"),
};

let spaces = [];
let cards = [];
let openTabs = [];
let activeSpaceId = "all";
let currentWindowId = null;
let searchQuery = "";
let memoryDebounce = null;

// Cache windowId on load so chrome.sidePanel.open() runs synchronously inside user clicks.
chrome.windows?.getCurrent?.((win) => {
  if (win?.id !== undefined) currentWindowId = win.id;
});

function openSidePanelSync(pending = null) {
  if (pending?.pendingFold) {
    chrome.storage.session.set({ pendingFold: { ...pending.pendingFold, ts: Date.now() } });
  }
  if (pending?.pendingPrompt) {
    chrome.storage.session.set({
      pendingPrompt: {
        text: pending.pendingPrompt,
        taskId: pending.pendingTaskId || null,
        autoSend: Boolean(pending.autoSend),
        ts: Date.now(),
      },
    });
  }
  if (chrome.sidePanel?.open && currentWindowId !== null) {
    chrome.sidePanel.open({ windowId: currentWindowId }).catch(() => {
      chrome.runtime.sendMessage({ type: "OPEN_SIDEPANEL", ...(pending || {}) });
    });
  } else {
    chrome.runtime.sendMessage({ type: "OPEN_SIDEPANEL", ...(pending || {}) });
  }
}

function showNotice(text, autoHideMs = 0) {
  els.noticeBar.textContent = text;
  els.noticeBar.classList.remove("hidden");
  clearTimeout(showNotice._t);
  if (autoHideMs > 0) {
    showNotice._t = setTimeout(() => els.noticeBar.classList.add("hidden"), autoHideMs);
  }
}

function setConn(online, label) {
  els.connDot.className = `dot ${online ? "online" : "offline"}`;
  els.connLabel.textContent = label;
}

function updateAtmosphere() {
  const idx = spaces.findIndex((s) => s.id === activeSpaceId);
  const glow = idx >= 0 ? SPACE_GLOWS[idx % SPACE_GLOWS.length] : SPACE_GLOWS[0];
  els.atmosphere.style.setProperty("--space-glow", glow);
}

function renderSpaces() {
  updateAtmosphere();
  els.spacesNav.innerHTML = [
    `<button class="space-link ${activeSpaceId === "all" ? "active" : ""}" data-space="all">All</button>`,
    ...spaces.map(
      (s) =>
        `<button class="space-link ${activeSpaceId === s.id ? "active" : ""}" data-space="${escapeHtml(s.id)}">${escapeHtml(s.name)}</button>`
    ),
    `<button class="space-link" data-space="__new__">+ New</button>`,
  ].join("");

  els.spacesNav.querySelectorAll(".space-link").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.space;
      if (id === "__new__") {
        els.spaceModal.classList.remove("hidden");
        els.spaceNameInput.focus();
        return;
      }
      activeSpaceId = id;
      await saveSettings({ activeSpaceId });
      renderSpaces();
      await loadCards();
    });
  });
}

function renderLiveTabs() {
  els.tidyCount.textContent = String(openTabs.length);
  if (!openTabs.length) {
    els.liveTabsStrip.classList.add("hidden");
    return;
  }
  els.liveTabsStrip.classList.remove("hidden");
  els.liveTabsHeading.textContent = `Open · ${openTabs.length}`;
  els.liveTabsList.innerHTML = openTabs
    .slice(0, 10)
    .map((t) => {
      const fav = t.favIconUrl && /^https?:\/\//i.test(t.favIconUrl)
        ? `<img class="live-tab-fav" src="${escapeHtml(t.favIconUrl)}" alt="" />`
        : `<span class="dot"></span>`;
      return `
        <button class="live-tab-chip" data-tab-id="${t.id}" title="${escapeHtml(t.url)}">
          ${fav}
          <span class="live-tab-text">${escapeHtml(t.title)}</span>
        </button>`;
    })
    .join("");

  els.liveTabsList.querySelectorAll(".live-tab-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      chrome.runtime.sendMessage({ type: "FOCUS_TAB", tabId: Number(btn.dataset.tabId) });
    });
  });
}

function renderChecklistHtml(card) {
  const lines = String(card.summary_md || "").split("\n");
  const hasTasks = lines.some((l) => /^\s*-\s+\[[ xX]\]\s+/.test(l));
  if (!hasTasks) {
    return card.summary_md ? `<div class="card-copy">${renderSafeMarkdown(card.summary_md)}</div>` : "";
  }
  const items = lines
    .map((line, idx) => {
      const m = line.match(/^\s*-\s+\[([ xX])\]\s+(.*)$/);
      if (!m) {
        return line.trim() ? `<div class="card-copy">${renderSafeMarkdown(line)}</div>` : "";
      }
      const checked = m[1].toLowerCase() === "x";
      return `
        <label class="checklist-item ${checked ? "done" : ""}" data-card-check="${escapeHtml(card.id)}" data-line="${idx}">
          <input type="checkbox" ${checked ? "checked" : ""} />
          <span>${escapeHtml(m[2])}</span>
        </label>`;
    })
    .join("");
  return `<div class="checklist">${items}</div>`;
}

function buildCardHtml(c) {
  const isReddit = c.kind === "reddit" || (c.subtitle || "").startsWith("r/");
  const hasThumb = Boolean(c.thumbnail_url && !isReddit && c.kind !== "note");
  const hoverPill = `
    <div class="card-hover-pill">
      <button class="hover-act primary" data-action="fold" data-id="${escapeHtml(c.id)}">Ask</button>
      <button class="hover-act" data-action="pin" data-id="${escapeHtml(c.id)}" title="${c.pinned ? "Unpin" : "Pin"}">${c.pinned ? "★" : "☆"}</button>
      <button class="hover-act" data-action="archive" data-id="${escapeHtml(c.id)}" title="Archive">✕</button>
    </div>`;

  // Full-bleed editorial image card
  if (hasThumb) {
    return `
      <article class="card kind-${escapeHtml(c.kind)} has-thumb" data-id="${escapeHtml(c.id)}" data-url="${escapeHtml(c.source_url || "")}">
        ${hoverPill}
        <div class="thumb-wrap">
          <img class="card-thumb" src="${escapeHtml(c.thumbnail_url)}" alt="" loading="lazy" />
          <div class="thumb-scrim">
            <span class="thumb-domain">${escapeHtml(c.subtitle || c.source_domain || "Web")}</span>
            <h3 class="thumb-title">${escapeHtml(c.title)}</h3>
          </div>
        </div>
      </article>`;
  }

  // Reddit magazine pull-quote card
  if (isReddit) {
    const quoteText = (c.summary_md || c.title).replace(/^#+\s*/gm, "").trim().slice(0, 260);
    return `
      <article class="card kind-reddit" data-id="${escapeHtml(c.id)}" data-url="${escapeHtml(c.source_url || "")}">
        ${hoverPill}
        <div class="card-body">
          <div class="card-kicker reddit">${escapeHtml(c.subtitle || "Reddit")}${c.pinned ? " · ★" : ""}</div>
          <blockquote class="reddit-quote">“${escapeHtml(quoteText)}”</blockquote>
          <div class="reddit-meta">${escapeHtml(c.title)}</div>
        </div>
      </article>`;
  }

  // Project Space anchor card
  if (c.kind === "project") {
    return `
      <article class="card kind-project" data-id="${escapeHtml(c.id)}">
        ${hoverPill}
        <div class="card-body">
          <div class="card-kicker project"><span class="dot accent"></span>${escapeHtml(c.subtitle || "Project Space")}</div>
          <h3 class="card-title">${escapeHtml(c.title)}</h3>
          ${c.summary_md ? `<div class="card-copy">${renderSafeMarkdown(c.summary_md)}</div>` : ""}
          <div class="project-footer">
            <span>Open with Jarvis →</span>
          </div>
        </div>
      </article>`;
  }

  // Tactile note / live checklist card
  if (c.kind === "note") {
    return `
      <article class="card kind-note" data-id="${escapeHtml(c.id)}">
        ${hoverPill}
        <div class="card-body">
          <div class="card-kicker">${c.pinned ? "★ Note" : "Note"}</div>
          <h3 class="card-title">${escapeHtml(c.title)}</h3>
          ${renderChecklistHtml(c)}
        </div>
      </article>`;
  }

  // Brief / Article text card
  return `
    <article class="card kind-${escapeHtml(c.kind)}" data-id="${escapeHtml(c.id)}" data-url="${escapeHtml(c.source_url || "")}">
      ${hoverPill}
      <div class="card-body">
        <div class="card-kicker ${c.kind === "brief" ? "brief" : ""}">${escapeHtml(c.subtitle || c.source_domain || c.kind)}</div>
        <h3 class="card-title">${escapeHtml(c.title)}</h3>
        ${c.summary_md ? `<div class="card-copy">${renderSafeMarkdown(c.summary_md.slice(0, 380))}</div>` : ""}
      </div>
    </article>`;
}

function renderCards() {
  const q = searchQuery.trim().toLowerCase();
  const filtered = cards.filter((c) => {
    if (activeSpaceId !== "all" && c.space_id !== activeSpaceId) return false;
    if (!q) return true;
    const hay = `${c.title} ${c.subtitle} ${c.summary_md} ${c.source_domain}`.toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    els.masonryGrid.innerHTML = "";
    els.emptyBoard.classList.toggle("hidden", Boolean(q && !els.memoryBand.classList.contains("hidden")));
    return;
  }
  els.emptyBoard.classList.add("hidden");
  els.masonryGrid.innerHTML = filtered.map(buildCardHtml).join("");

  // Click card body -> unfold URL or open Side Panel for project cards
  els.masonryGrid.querySelectorAll(".card").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (e.target.closest(".card-hover-pill") || e.target.closest(".checklist-item")) return;
      const card = cards.find((item) => item.id === el.dataset.id);
      if (!card) return;
      if (card.source_url) {
        window.location.href = card.source_url;
      } else {
        openSidePanelSync({
          pendingFold: {
            title: card.title,
            url: card.source_url,
            subtitle: card.subtitle,
            kind: card.kind,
            text: card.summary_md || card.title,
          },
        });
      }
    });
  });

  // Live clickable checkboxes directly on Note cards
  els.masonryGrid.querySelectorAll("[data-card-check]").forEach((label) => {
    const cb = label.querySelector("input");
    cb.addEventListener("change", async (e) => {
      e.stopPropagation();
      const card = cards.find((item) => item.id === label.dataset.cardCheck);
      if (!card) return;
      const idx = Number(label.dataset.line);
      const lines = String(card.summary_md || "").split("\n");
      if (lines[idx] !== undefined) {
        lines[idx] = lines[idx].replace(/\[[ xX]\]/, cb.checked ? "[x]" : "[ ]");
        card.summary_md = lines.join("\n");
        label.classList.toggle("done", cb.checked);
        try {
          await bridgeFetch(`/v1/cards/${card.id}`, {
            method: "PATCH",
            body: { summary_md: card.summary_md },
          });
        } catch {
          // Offline
        }
      }
    });
  });

  // Whisper-quiet hover actions
  els.masonryGrid.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const card = cards.find((item) => item.id === btn.dataset.id);
      if (!card) return;
      const action = btn.dataset.action;
      if (action === "fold") {
        openSidePanelSync({
          pendingFold: {
            title: card.title,
            url: card.source_url,
            subtitle: card.subtitle,
            kind: card.kind,
            text: card.summary_md || card.title,
          },
        });
      } else if (action === "pin") {
        try {
          const res = await bridgeFetch(`/v1/cards/${card.id}`, {
            method: "PATCH",
            body: { pinned: !card.pinned },
          });
          Object.assign(card, res.card);
          renderCards();
        } catch {}
      } else if (action === "archive") {
        try {
          await bridgeFetch(`/v1/cards/${card.id}`, {
            method: "PATCH",
            body: { archived: true },
          });
          cards = cards.filter((item) => item.id !== card.id);
          renderCards();
        } catch {}
      }
    });
  });
}

async function queryWebMemoryLive(q) {
  if (q.length < 3) {
    els.memoryBand.classList.add("hidden");
    els.memoryResults.innerHTML = "";
    return;
  }
  try {
    const qs = new URLSearchParams({ q, limit: "4" });
    if (activeSpaceId !== "all") qs.set("space_id", activeSpaceId);
    const res = await bridgeFetch(`/v1/search/web?${qs.toString()}`);
    const hits = res.hits || [];
    if (!hits.length) {
      els.memoryBand.classList.add("hidden");
      return;
    }
    els.memoryBand.classList.remove("hidden");
    els.memoryResults.innerHTML = hits
      .map(
        (h) => `
        <article class="card kind-brief" data-mem-url="${escapeHtml(h.url)}">
          <div class="card-hover-pill">
            <button class="hover-act primary" data-mem-ask="${h.id}">Ask</button>
          </div>
          <div class="card-body">
            <div class="card-kicker ${h.extractor_kind === "reddit" ? "reddit" : "brief"}">${escapeHtml(h.domain)} · Web Memory</div>
            <h3 class="card-title">${escapeHtml(h.title)}</h3>
            <div class="card-copy">${renderSafeMarkdown(h.text.slice(0, 220))}</div>
          </div>
        </article>`
      )
      .join("");
    els.memoryResults.querySelectorAll("[data-mem-ask]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const hit = hits.find((x) => String(x.id) === btn.dataset.memAsk);
        if (!hit) return;
        openSidePanelSync({
          pendingFold: { title: hit.title, url: hit.url, subtitle: hit.domain, kind: hit.extractor_kind, text: hit.text },
        });
      });
    });
    els.memoryResults.querySelectorAll("[data-mem-url]").forEach((cardEl) => {
      cardEl.addEventListener("click", () => {
        if (cardEl.dataset.memUrl) window.location.href = cardEl.dataset.memUrl;
      });
    });
  } catch {
    els.memoryBand.classList.add("hidden");
  }
}

async function loadCards() {
  try {
    const qs = activeSpaceId !== "all" ? `?space_id=${encodeURIComponent(activeSpaceId)}` : "";
    const res = await bridgeFetch(`/v1/cards${qs}`);
    cards = res.cards || [];
    await chrome.storage.local.set({ cachedCards: cards });
    renderCards();
  } catch {
    renderCards();
  }
}

function refreshOpenTabs() {
  chrome.runtime.sendMessage({ type: "LIST_OPEN_TABS" }, (res) => {
    if (res?.ok) {
      openTabs = res.tabs || [];
      renderLiveTabs();
    }
  });
}

async function init() {
  const settings = await getSettings();
  activeSpaceId = settings.activeSpaceId || "all";

  const cached = await chrome.storage.local.get({ cachedSpaces: [], cachedCards: [] });
  spaces = cached.cachedSpaces;
  cards = cached.cachedCards;
  renderSpaces();
  renderCards();
  refreshOpenTabs();

  try {
    const [health, spacesRes] = await Promise.all([
      bridgeFetch("/v1/health"),
      bridgeFetch("/v1/spaces"),
    ]);
    setConn(true, "Jarvis ready");
    els.noticeBar.classList.add("hidden");
    spaces = spacesRes.spaces || [];
    await chrome.storage.local.set({ cachedSpaces: spaces });
    renderSpaces();
    await loadCards();
  } catch (err) {
    setConn(false, err.code === "unpaired" ? "Pair in Side Panel" : "Offline · Cached");
    showNotice(err.message);
  }
}

// Instant Spotlight Omnibar interactions
els.omniInput.addEventListener("input", () => {
  searchQuery = els.omniInput.value;
  renderCards();
  clearTimeout(memoryDebounce);
  memoryDebounce = setTimeout(() => queryWebMemoryLive(searchQuery.trim()), 180);
});

els.omniInput.addEventListener("keydown", (e) => {
  const q = els.omniInput.value.trim();
  if (!q) return;
  if (e.key === "Tab") {
    e.preventDefault();
    window.location.href = `https://www.reddit.com/search/?q=${encodeURIComponent(q)}`;
  } else if (e.key === "Enter" && e.shiftKey) {
    e.preventDefault();
    window.location.href = `https://www.google.com/search?q=${encodeURIComponent(q)}`;
  }
});

els.omnibarForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = els.omniInput.value.trim();
  if (!q) return;
  if (/^https?:\/\//i.test(q)) {
    window.location.href = q;
    return;
  }
  openSidePanelSync({ pendingPrompt: q, autoSend: true });
});

els.redditSearchBtn.addEventListener("click", () => {
  const q = els.omniInput.value.trim();
  window.location.href = q ? `https://www.reddit.com/search/?q=${encodeURIComponent(q)}` : "https://www.reddit.com/";
});

els.webSearchBtn.addEventListener("click", () => {
  const q = els.omniInput.value.trim();
  if (q) window.location.href = `https://www.google.com/search?q=${encodeURIComponent(q)}`;
});

// Zero-modal Ctrl+V drop anywhere on canvas
window.addEventListener("paste", async (e) => {
  if (document.activeElement && ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  const text = (e.clipboardData?.getData("text") || "").trim();
  if (!text) return;
  const isUrl = /^https?:\/\/\S+$/i.test(text);
  let kind = "note";
  let title = text.split("\n")[0].slice(0, 80);
  let subtitle = "Dropped Note";
  let sourceUrl = "";
  let summary = text;

  if (isUrl) {
    sourceUrl = text;
    try {
      const u = new URL(text);
      const host = u.hostname.replace(/^www\./, "");
      if (host === "reddit.com" || host.endsWith(".reddit.com")) {
        kind = "reddit";
        const m = u.pathname.match(/\/r\/([^/]+)/i);
        subtitle = m ? `r/${m[1]}` : "Reddit";
        title = u.pathname.split("/").filter(Boolean).pop()?.replace(/[_-]+/g, " ") || host;
      } else {
        kind = "web";
        subtitle = host;
        title = host + (u.pathname !== "/" ? u.pathname.slice(0, 48) : "");
      }
      summary = "";
    } catch {}
  }

  try {
    const res = await bridgeFetch("/v1/cards", {
      method: "POST",
      body: {
        space_id: activeSpaceId === "all" ? null : activeSpaceId,
        kind,
        title,
        subtitle,
        summary_md: summary,
        source_url: sourceUrl,
      },
    });
    cards.unshift(res.card);
    renderCards();
    showNotice(`Saved "${title.slice(0, 42)}" to your Board.`, 2800);
  } catch (err) {
    showNotice(err.message, 3500);
  }
});

// Floating Dock & Modals
els.openPanelBtn.addEventListener("click", () => openSidePanelSync());

function openTidyModal() {
  chrome.runtime.sendMessage({ type: "LIST_OPEN_TABS" }, (res) => {
    openTabs = res?.ok ? res.tabs : [];
    renderLiveTabs();
    els.foldStatusMsg.textContent = "";
    els.foldSpaceSelect.innerHTML = spaces.length
      ? spaces.map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`).join("")
      : `<option value="">Home</option>`;
    if (activeSpaceId !== "all") els.foldSpaceSelect.value = activeSpaceId;
    if (!openTabs.length) {
      els.foldTabsList.innerHTML = `<div class="modal-sub">No open web tabs to tidy right now.</div>`;
    } else {
      els.foldTabsList.innerHTML = openTabs
        .map((t) => {
          let host = "";
          try { host = new URL(t.url).hostname.replace(/^www\./, ""); } catch {}
          return `
            <label class="fold-tab-row">
              <input type="checkbox" class="fold-tab-cb" value="${t.id}" checked />
              <span class="fold-tab-title" title="${escapeHtml(t.url)}">${escapeHtml(t.title)}</span>
              <span class="fold-tab-host">${escapeHtml(host)}</span>
            </label>`;
        })
        .join("");
    }
    els.foldModal.classList.remove("hidden");
  });
}

els.tidyTabsBtn.addEventListener("click", openTidyModal);
els.synthesizeStripBtn.addEventListener("click", openTidyModal);

els.runFoldBtn.addEventListener("click", async () => {
  const checkedIds = Array.from(els.foldTabsList.querySelectorAll(".fold-tab-cb:checked")).map((cb) => Number(cb.value));
  if (!checkedIds.length) {
    els.foldStatusMsg.textContent = "Select at least one tab.";
    return;
  }
  els.runFoldBtn.disabled = true;
  els.foldStatusMsg.textContent = `Reading ${checkedIds.length} tab(s)…`;
  try {
    const extRes = await new Promise((resolve) =>
      chrome.runtime.sendMessage({ type: "EXTRACT_TABS", tabIds: checkedIds }, resolve)
    );
    const extracted = extRes?.extracted || [];
    if (!extracted.length) throw new Error("Could not read text from the selected tabs.");
    els.foldStatusMsg.textContent = `Synthesizing ${extracted.length} tab(s)…`;
    const session = await bridgeFetch("/v1/fold/session", {
      method: "POST",
      body: {
        space_id: els.foldSpaceSelect.value || null,
        tabs: extracted,
        create_card: els.foldCreateCard.checked,
        start_chat: els.foldStartChat.checked,
        index_web_memory: els.foldIndexMem.checked,
      },
    });
    if (els.foldCloseTabs.checked) {
      const ids = extracted.map((t) => t.tabId).filter((id) => typeof id === "number");
      chrome.runtime.sendMessage({ type: "CLOSE_TABS", tabIds: ids });
    }
    els.foldModal.classList.add("hidden");
    await loadCards();
    refreshOpenTabs();
    if (els.foldStartChat.checked && session.task_id) {
      openSidePanelSync({
        pendingTaskId: session.task_id,
        pendingPrompt: session.suggested_prompt,
        autoSend: true,
      });
    }
  } catch (err) {
    els.foldStatusMsg.textContent = err.message || "Could not tidy tabs.";
  } finally {
    els.runFoldBtn.disabled = false;
  }
});

const openNoteModal = () => {
  els.noteModal.classList.remove("hidden");
  els.noteTitleInput.focus();
};
els.addNoteBtn.addEventListener("click", openNoteModal);
els.emptyNoteBtn.addEventListener("click", openNoteModal);
els.emptySpaceBtn.addEventListener("click", () => {
  els.spaceModal.classList.remove("hidden");
  els.spaceNameInput.focus();
});

document.querySelectorAll("[data-close]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById(btn.dataset.close)?.classList.add("hidden");
  });
});

els.saveSpaceBtn.addEventListener("click", async () => {
  const name = els.spaceNameInput.value.trim();
  if (!name) return;
  const folder = els.spaceFolderInput.value.trim();
  try {
    const res = await bridgeFetch("/v1/spaces", {
      method: "POST",
      body: { name, folders: folder ? [folder] : [] },
    });
    spaces.push(res.space);
    activeSpaceId = res.space.id;
    await saveSettings({ activeSpaceId });
    els.spaceNameInput.value = "";
    els.spaceFolderInput.value = "";
    els.spaceModal.classList.add("hidden");
    renderSpaces();
    await loadCards();
  } catch (err) {
    showNotice(err.message, 3500);
  }
});

els.saveNoteBtn.addEventListener("click", async () => {
  const title = els.noteTitleInput.value.trim();
  if (!title) return;
  try {
    const res = await bridgeFetch("/v1/cards", {
      method: "POST",
      body: {
        space_id: activeSpaceId === "all" ? null : activeSpaceId,
        kind: "note",
        title,
        subtitle: "Note",
        summary_md: els.noteBodyInput.value.trim(),
        pinned: true,
      },
    });
    cards.unshift(res.card);
    els.noteTitleInput.value = "";
    els.noteBodyInput.value = "";
    els.noteModal.classList.add("hidden");
    renderCards();
  } catch (err) {
    showNotice(err.message, 3500);
  }
});

init();
