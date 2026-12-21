import {
  bridgeFetch,
  escapeHtml,
  getSettings,
  renderSafeMarkdown,
  saveSettings,
} from "../shared/api.js";

const els = {
  connDot: document.getElementById("connDot"),
  connLabel: document.getElementById("connLabel"),
  spacesBar: document.getElementById("spacesBar"),
  omnibarForm: document.getElementById("omnibarForm"),
  omniInput: document.getElementById("omniInput"),
  offlineNotice: document.getElementById("offlineNotice"),
  masonryGrid: document.getElementById("masonryGrid"),
  emptyBoard: document.getElementById("emptyBoard"),
  tabsPill: document.getElementById("tabsPill"),
  tabsCount: document.getElementById("tabsCount"),
  addNoteBtn: document.getElementById("addNoteBtn"),
  openPanelBtn: document.getElementById("openPanelBtn"),
  emptyNoteBtn: document.getElementById("emptyNoteBtn"),
  emptySpaceBtn: document.getElementById("emptySpaceBtn"),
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
let memoryHits = [];
let openTabs = [];
let activeSpaceId = "all";
let omniMode = "ask";
let boardFilter = "";

function setConn(online, label) {
  els.connDot.className = `pill-dot ${online ? "online" : "offline"}`;
  els.connLabel.textContent = label;
}

function renderSpaces() {
  const pills = [
    `<button class="space-pill ${activeSpaceId === "all" ? "active" : ""}" data-space="all">All</button>`,
    ...spaces.map(
      (s) => `<button class="space-pill ${activeSpaceId === s.id ? "active" : ""}" data-space="${escapeHtml(s.id)}">${escapeHtml(s.name)}</button>`
    ),
    `<button class="space-pill" data-space="__new__">+ Space</button>`,
  ];
  els.spacesBar.innerHTML = pills.join("");
  els.spacesBar.querySelectorAll(".space-pill").forEach((btn) => {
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

function renderCards() {
  const filtered = cards.filter((c) => {
    if (activeSpaceId !== "all" && c.space_id !== activeSpaceId) return false;
    if (!boardFilter) return true;
    const hay = `${c.title} ${c.subtitle} ${c.summary_md} ${c.source_domain}`.toLowerCase();
    return hay.includes(boardFilter.toLowerCase());
  });

  if (!filtered.length) {
    els.masonryGrid.innerHTML = "";
    els.emptyBoard.classList.remove("hidden");
    return;
  }
  els.emptyBoard.classList.add("hidden");

  els.masonryGrid.innerHTML = filtered
    .map((c) => {
      const isReddit = c.kind === "reddit" || (c.subtitle || "").startsWith("r/");
      const badgeClass = isReddit ? "reddit" : c.kind === "project" ? "project" : "";
      const badgeLabel = c.subtitle || c.source_domain || c.kind;
      const thumbHtml = c.thumbnail_url
        ? `<img class="card-thumb" src="${escapeHtml(c.thumbnail_url)}" alt="" loading="lazy" />`
        : "";
      const unfoldBtn = c.source_url
        ? `<a class="btn" href="${escapeHtml(c.source_url)}">Unfold</a>`
        : "";
      return `
        <article class="card kind-${escapeHtml(c.kind)}" data-id="${escapeHtml(c.id)}">
          ${thumbHtml}
          <div class="card-body">
            <div class="card-top">
              <span class="card-badge ${badgeClass}">${escapeHtml(badgeLabel)}</span>
              ${c.pinned ? `<span class="pill">Pinned</span>` : ""}
            </div>
            <h3 class="card-title">${escapeHtml(c.title)}</h3>
            ${c.summary_md ? `<div class="card-summary">${renderSafeMarkdown(c.summary_md)}</div>` : ""}
            <div class="card-actions">
              ${unfoldBtn}
              <button class="btn" data-action="fold" data-id="${escapeHtml(c.id)}">Fold to Chat</button>
              <span class="spacer"></span>
              <button class="btn btn-ghost" data-action="pin" data-id="${escapeHtml(c.id)}" title="${c.pinned ? "Unpin" : "Pin"}">${c.pinned ? "★" : "☆"}</button>
              <button class="btn btn-ghost" data-action="archive" data-id="${escapeHtml(c.id)}" title="Archive">✕</button>
            </div>
          </div>
        </article>`;
    })
    .join("");

  els.masonryGrid.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const card = cards.find((item) => item.id === btn.dataset.id);
      if (!card) return;
      const action = btn.dataset.action;
      if (action === "fold") {
        chrome.runtime.sendMessage({
          type: "OPEN_SIDEPANEL",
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
        } catch {
          // Offline
        }
      } else if (action === "archive") {
        try {
          await bridgeFetch(`/v1/cards/${card.id}`, {
            method: "PATCH",
            body: { archived: true },
          });
          cards = cards.filter((item) => item.id !== card.id);
          renderCards();
        } catch {
          // Offline
        }
      }
    });
  });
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

async function init() {
  const settings = await getSettings();
  activeSpaceId = settings.activeSpaceId || "all";

  // Instant paint from offline cache
  const cached = await chrome.storage.local.get({ cachedSpaces: [], cachedCards: [] });
  spaces = cached.cachedSpaces;
  cards = cached.cachedCards;
  renderSpaces();
  renderCards();

  // Open tabs count pill
  chrome.runtime.sendMessage({ type: "LIST_OPEN_TABS" }, (res) => {
    if (res?.ok) {
      openTabs = res.tabs || [];
      const count = openTabs.length;
      els.tabsCount.textContent = `${count} open tab${count === 1 ? "" : "s"} · Fold`;
    }
  });

  try {
    const [health, spacesRes] = await Promise.all([
      bridgeFetch("/v1/health"),
      bridgeFetch("/v1/spaces"),
    ]);
    setConn(true, health.model || "Jarvis Ready");
    els.offlineNotice.classList.add("hidden");
    spaces = spacesRes.spaces || [];
    await chrome.storage.local.set({ cachedSpaces: spaces });
    renderSpaces();
    await loadCards();
  } catch (err) {
    setConn(false, err.code === "unpaired" ? "Pair in Side Panel" : "Offline · Cached");
    els.offlineNotice.textContent = err.message;
    els.offlineNotice.classList.remove("hidden");
  }
}

async function searchWebMemory(query) {
  const q = query.trim();
  if (!q) {
    memoryHits = [];
    renderCards();
    return;
  }
  try {
    const qs = new URLSearchParams({ q });
    if (activeSpaceId !== "all") qs.set("space_id", activeSpaceId);
    const res = await bridgeFetch(`/v1/search/web?${qs.toString()}`);
    memoryHits = res.hits || [];
    if (!memoryHits.length) {
      els.masonryGrid.innerHTML = "";
      els.emptyBoard.classList.remove("hidden");
      return;
    }
    els.emptyBoard.classList.add("hidden");
    els.masonryGrid.innerHTML = memoryHits
      .map(
        (h) => `
        <article class="card kind-brief">
          <div class="card-body">
            <div class="card-top">
              <span class="card-badge ${h.extractor_kind === "reddit" ? "reddit" : ""}">${escapeHtml(h.domain)}</span>
              <span class="pill">Web Memory</span>
            </div>
            <h3 class="card-title">${escapeHtml(h.title)}</h3>
            <div class="card-summary">${renderSafeMarkdown(h.text.slice(0, 420))}</div>
            <div class="card-actions">
              <a class="btn" href="${escapeHtml(h.url)}">Unfold</a>
              <button class="btn" data-mem-fold="${h.id}">Fold to Chat</button>
            </div>
          </div>
        </article>`
      )
      .join("");
    els.masonryGrid.querySelectorAll("[data-mem-fold]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const hit = memoryHits.find((item) => String(item.id) === btn.dataset.memFold);
        if (!hit) return;
        chrome.runtime.sendMessage({
          type: "OPEN_SIDEPANEL",
          pendingFold: {
            title: hit.title,
            url: hit.url,
            subtitle: hit.domain,
            kind: hit.extractor_kind,
            text: hit.text,
          },
        });
      });
    });
  } catch (err) {
    els.offlineNotice.textContent = err.message;
    els.offlineNotice.classList.remove("hidden");
  }
}

// Omnibar modes & submission
document.querySelectorAll(".omni-mode").forEach((btn) => {
  btn.addEventListener("click", () => {
    omniMode = btn.dataset.mode;
    document.querySelectorAll(".omni-mode").forEach((b) => b.classList.toggle("active", b === btn));
    if (omniMode === "board") {
      boardFilter = els.omniInput.value.trim();
      renderCards();
    } else if (omniMode === "memory") {
      searchWebMemory(els.omniInput.value.trim());
    } else {
      boardFilter = "";
      renderCards();
    }
  });
});

els.omniInput.addEventListener("input", () => {
  if (omniMode === "board") {
    boardFilter = els.omniInput.value.trim();
    renderCards();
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
  if (omniMode === "reddit") {
    window.location.href = `https://www.reddit.com/search/?q=${encodeURIComponent(q)}`;
  } else if (omniMode === "web") {
    window.location.href = `https://www.google.com/search?q=${encodeURIComponent(q)}`;
  } else if (omniMode === "board") {
    boardFilter = q;
    renderCards();
  } else if (omniMode === "memory") {
    searchWebMemory(q);
  } else {
    chrome.runtime.sendMessage({ type: "OPEN_SIDEPANEL", pendingPrompt: q });
  }
});

// Modals & buttons
const openSidePanel = () => chrome.runtime.sendMessage({ type: "OPEN_SIDEPANEL" });
els.openPanelBtn.addEventListener("click", openSidePanel);

els.tabsPill.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "LIST_OPEN_TABS" }, (res) => {
    openTabs = res?.ok ? res.tabs : [];
    els.foldStatusMsg.textContent = "";
    els.foldSpaceSelect.innerHTML = spaces.length
      ? spaces.map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`).join("")
      : `<option value="">Home</option>`;
    if (activeSpaceId !== "all") els.foldSpaceSelect.value = activeSpaceId;
    if (!openTabs.length) {
      els.foldTabsList.innerHTML = `<div class="modal-sub">No foldable web tabs open in this window.</div>`;
    } else {
      els.foldTabsList.innerHTML = openTabs
        .map((t) => {
          let host = "";
          try { host = new URL(t.url).hostname; } catch {}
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
});

els.runFoldBtn.addEventListener("click", async () => {
  const checkedIds = Array.from(els.foldTabsList.querySelectorAll(".fold-tab-cb:checked")).map((cb) => Number(cb.value));
  if (!checkedIds.length) {
    els.foldStatusMsg.textContent = "Select at least one tab.";
    return;
  }
  els.runFoldBtn.disabled = true;
  els.foldStatusMsg.textContent = `Extracting ${checkedIds.length} tab(s)…`;
  try {
    const extRes = await new Promise((resolve) =>
      chrome.runtime.sendMessage({ type: "EXTRACT_TABS", tabIds: checkedIds }, resolve)
    );
    const extracted = extRes?.extracted || [];
    if (!extracted.length) {
      throw new Error("Could not extract readable text from the selected tabs.");
    }
    els.foldStatusMsg.textContent = `Folding ${extracted.length} tab(s) into Jarvis…`;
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
      const foldedTabIds = extracted.map((t) => t.tabId).filter((id) => typeof id === "number");
      chrome.runtime.sendMessage({ type: "CLOSE_TABS", tabIds: foldedTabIds });
    }
    els.foldModal.classList.add("hidden");
    await loadCards();
    if (els.foldStartChat.checked && session.task_id) {
      chrome.runtime.sendMessage({
        type: "OPEN_SIDEPANEL",
        pendingTaskId: session.task_id,
        pendingPrompt: session.suggested_prompt,
        autoSend: true,
      });
    }
  } catch (err) {
    els.foldStatusMsg.textContent = err.message || "Fold session failed.";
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
    els.offlineNotice.textContent = err.message;
    els.offlineNotice.classList.remove("hidden");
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
    els.offlineNotice.textContent = err.message;
    els.offlineNotice.classList.remove("hidden");
  }
});

init();
