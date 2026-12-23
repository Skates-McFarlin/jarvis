import {
  bridgeFetch,
  estimateTokens,
  escapeHtml,
  formatTokens,
  getSettings,
  renderSafeMarkdown,
  saveSettings,
  streamChat,
} from "../shared/api.js";

const els = {
  statusOrb: document.getElementById("statusOrb"),
  spaceSelect: document.getElementById("spaceSelect"),
  historyBtn: document.getElementById("historyBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  menuBtn: document.getElementById("menuBtn"),
  historyPanel: document.getElementById("historyPanel"),
  closeHistoryBtn: document.getElementById("closeHistoryBtn"),
  historyList: document.getElementById("historyList"),
  menuPanel: document.getElementById("menuPanel"),
  closeMenuBtn: document.getElementById("closeMenuBtn"),
  modeFastBtn: document.getElementById("modeFastBtn"),
  modeDeepBtn: document.getElementById("modeDeepBtn"),
  devBridgeOnBtn: document.getElementById("devBridgeOnBtn"),
  devBridgeOffBtn: document.getElementById("devBridgeOffBtn"),
  devBridgeSub: document.getElementById("devBridgeSub"),
  connDetailText: document.getElementById("connDetailText"),
  pairCmd: document.getElementById("pairCmd"),
  copyCmdBtn: document.getElementById("copyCmdBtn"),
  portInput: document.getElementById("portInput"),
  tokenInput: document.getElementById("tokenInput"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  settingsMsg: document.getElementById("settingsMsg"),
  toast: document.getElementById("toast"),
  chatStream: document.getElementById("chatStream"),
  welcomeView: document.getElementById("welcomeView"),
  welcomeTitle: document.getElementById("welcomeTitle"),
  welcomeSub: document.getElementById("welcomeSub"),
  lensRow: document.getElementById("lensRow"),
  contextStrip: document.getElementById("contextStrip"),
  saveBoardBtn: document.getElementById("saveBoardBtn"),
  promptInput: document.getElementById("promptInput"),
  sendBtn: document.getElementById("sendBtn"),
  stopBtn: document.getElementById("stopBtn"),
  phaseNote: document.getElementById("phaseNote"),
};

let activeTaskId = null;
let mode = "fast";
let spaces = [];
let activeTabMeta = null;
let autoIncludeActiveTab = true;
let pinnedAttachments = [];
let activeAbort = null;
// Errors the open localhost page has logged.
let consoleReport = { url: "", errors: [] };
const CONSOLE_POLL_MS = 3000;

function showToast(msg, isError = false) {
  els.toast.textContent = msg;
  els.toast.classList.toggle("error", isError);
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => els.toast.classList.add("hidden"), 3200);
}

function setStatus(online, detail) {
  els.statusOrb.className = `orb ${online ? "online" : "offline"}`;
  els.statusOrb.title = detail;
  els.connDetailText.textContent = detail;
}

function activeSpaceName() {
  const val = els.spaceSelect.value;
  if (!val || val === "all") return "your workspace";
  const match = spaces.find((s) => s.id === val);
  return match ? match.name : "your workspace";
}

function renderContextStrip() {
  const pills = [];

  // 1. Auto-tracked active browser tab pill
  if (activeTabMeta && !activeTabMeta.blocked) {
    if (autoIncludeActiveTab) {
      const label = activeTabMeta.isReddit
        ? `${activeTabMeta.subreddit || "Reddit"} · ${activeTabMeta.title}`
        : `Reading ${activeTabMeta.domain || activeTabMeta.title}`;
      const cls = activeTabMeta.isReddit ? "ctx-pill reddit" : "ctx-pill linked";
      pills.push(`
        <button class="${cls}" id="autoTabPill" title="Click to detach this tab from your next message">
          <span class="dot online"></span>
          <span class="ctx-pill-text">${escapeHtml(label)}</span>
          <span class="ctx-x">×</span>
        </button>`);
    } else {
      pills.push(`
        <button class="ctx-pill" id="autoTabPill" title="Click to include the current tab as context">
          <span>+ This page</span>
        </button>`);
    }
  } else if (!pinnedAttachments.length) {
    pills.push(`<span class="ctx-pill" style="cursor:default;opacity:0.7">Local ${escapeHtml(activeSpaceName())}</span>`);
  }

  const errorCount = consoleReport.errors.length;
  if (errorCount) {
    pills.push(`
      <button class="ctx-pill errors" id="consoleErrorsPill" title="Send these errors to Code mode in Jarvis Desktop:\n${escapeHtml(consoleReport.errors.join("\n").slice(0, 600))}">
        <span class="ctx-pill-text">${errorCount} console error${errorCount === 1 ? "" : "s"} · Send to Jarvis</span>
      </button>`);
  }

  // 2. Explicitly folded quotes / Board cards
  pinnedAttachments.forEach((item, idx) => {
    const tok = formatTokens(estimateTokens(item.selection || item.text));
    const prefix = item.selection ? "Quote · " : "";
    pills.push(`
      <span class="ctx-pill pinned" title="${escapeHtml(item.url || item.title)}">
        <span class="ctx-pill-text">${escapeHtml(prefix + item.title)} · ${tok}</span>
        <span class="ctx-x" data-rm-idx="${idx}">×</span>
      </span>`);
  });

  els.contextStrip.innerHTML = pills.join("");
  els.saveBoardBtn.classList.toggle("hidden", !activeTabMeta || activeTabMeta.blocked);

  document.getElementById("consoleErrorsPill")?.addEventListener("click", sendConsoleErrors);
  document.getElementById("autoTabPill")?.addEventListener("click", () => {
    autoIncludeActiveTab = !autoIncludeActiveTab;
    renderContextStrip();
  });

  els.contextStrip.querySelectorAll("[data-rm-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      pinnedAttachments.splice(Number(btn.dataset.rmIdx), 1);
      renderContextStrip();
    });
  });
}

/** Read the console errors of the open page again, and redraw only when they changed. */
function refreshConsoleErrors() {
  if (document.hidden) return;
  if (!activeTabMeta?.isLocalDev) {
    showConsoleErrors({ url: "", errors: [] });
    return;
  }
  chrome.runtime.sendMessage({ type: "GET_CONSOLE_ERRORS" }, (res) => {
    if (!chrome.runtime.lastError && res?.ok) showConsoleErrors({ url: res.url, errors: res.errors });
  });
}

function showConsoleErrors(report) {
  if (JSON.stringify(report) === JSON.stringify(consoleReport)) return;
  consoleReport = report;
  renderContextStrip();
}

async function sendConsoleErrors() {
  try {
    const res = await bridgeFetch("/v1/dev/console", { method: "POST", body: consoleReport });
    showToast(`Sent ${res.accepted} error${res.accepted === 1 ? "" : "s"}. Finish the message in Jarvis Desktop.`);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderWelcomeLenses() {
  const spaceName = activeSpaceName();
  if (activeTabMeta && !activeTabMeta.blocked && activeTabMeta.isReddit) {
    els.welcomeTitle.textContent = activeTabMeta.subreddit || "Reddit Thread";
    els.welcomeSub.textContent = activeTabMeta.title;
    const lenses = [
      { label: `Compare this thread to ${spaceName}`, prompt: `Compare the ideas and recommendations in this Reddit thread against my ${spaceName} setup. Be concrete.` },
      { label: "Distill consensus, gotchas & best comments", prompt: "Distill this Reddit thread: what is the main consensus, what are the smartest gotchas, and what is actually worth acting on?" },
      { label: "Save key takeaways to Board", action: "save" },
    ];
    bindLenses(lenses);
    return;
  }

  if (activeTabMeta && !activeTabMeta.blocked) {
    els.welcomeTitle.textContent = activeTabMeta.domain || "Current Page";
    els.welcomeSub.textContent = activeTabMeta.title;
    const lenses = [
      { label: `How does this apply to ${spaceName}?`, prompt: `Summarize the most important points on this page and explain how they apply to ${spaceName}.` },
      { label: "Extract concise key takeaways", prompt: "Give me the 5 sharpest takeaways from this page with zero fluff." },
      { label: "Save to my Board", action: "save" },
    ];
    bindLenses(lenses);
    return;
  }

  els.welcomeTitle.textContent = `Ask ${spaceName}`;
  els.welcomeSub.textContent = "Switch to any Reddit thread or article and Jarvis will follow along automatically.";
  bindLenses([
    { label: `What's in my ${spaceName} workspace?`, prompt: `Give me a quick overview of what you know about ${spaceName} from my local files.` },
  ]);
}

function bindLenses(lenses) {
  els.lensRow.innerHTML = lenses
    .map((l, idx) => `<button class="lens-btn" data-lens="${idx}"><span>${escapeHtml(l.label)}</span><span class="lens-arrow">→</span></button>`)
    .join("");
  els.lensRow.querySelectorAll(".lens-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lens = lenses[Number(btn.dataset.lens)];
      if (lens.action === "save") {
        saveActiveTabToBoard();
      } else if (lens.prompt) {
        sendMessage(lens.prompt);
      }
    });
  });
}

async function refreshActiveTabMeta() {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: "GET_ACTIVE_TAB_META" }, (res) => {
      activeTabMeta = res?.ok ? res.meta : null;
      refreshConsoleErrors();
      renderContextStrip();
      renderWelcomeLenses();
      resolve(activeTabMeta);
    });
  });
}

async function extractActiveTab() {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendMessage({ type: "EXTRACT_ACTIVE_TAB" }, (res) => {
      if (chrome.runtime.lastError) {
        reject(new Error(chrome.runtime.lastError.message));
        return;
      }
      if (!res?.ok) {
        reject(new Error(res?.error || "Could not read active tab."));
        return;
      }
      resolve(res.data);
    });
  });
}

async function saveActiveTabToBoard() {
  try {
    const page = await extractActiveTab();
    const spaceVal = els.spaceSelect.value;
    await bridgeFetch("/v1/cards", {
      method: "POST",
      body: {
        space_id: spaceVal === "all" ? null : spaceVal,
        kind: page.kind === "reddit" ? "reddit" : "web",
        title: page.title,
        subtitle: page.subtitle || page.domain,
        summary_md: (page.selection || page.text).slice(0, 600),
        source_url: page.url,
        thumbnail_url: page.thumbnail_url || "",
        task_id: activeTaskId,
        snapshot: {
          url: page.url,
          title: page.title,
          kind: page.kind,
          text: page.text,
          selection: page.selection || "",
        },
      },
    });
    showToast("Saved to your Board");
  } catch (err) {
    showToast(err.message, true);
  }
}

function appendUserMessage(text) {
  els.welcomeView.classList.add("hidden");
  const row = document.createElement("div");
  row.className = "msg-user-row";
  const bubble = document.createElement("div");
  bubble.className = "msg-user";
  bubble.textContent = text;
  row.appendChild(bubble);
  els.chatStream.appendChild(row);
  els.chatStream.scrollTop = els.chatStream.scrollHeight;
}

function appendAssistantMessage(initialText = "", sources = []) {
  els.welcomeView.classList.add("hidden");
  const wrap = document.createElement("div");
  wrap.className = "msg-assistant";
  const body = document.createElement("div");
  body.className = "msg-body";
  body.innerHTML = renderSafeMarkdown(initialText);
  wrap.appendChild(body);
  const srcRow = document.createElement("div");
  srcRow.className = "msg-sources";
  if (sources.length) {
    srcRow.innerHTML = sources
      .map((s) => `<span class="source-pill ${s.reddit ? "reddit" : ""}">${escapeHtml(s.label)}</span>`)
      .join("");
  }
  wrap.appendChild(srcRow);
  els.chatStream.appendChild(wrap);
  els.chatStream.scrollTop = els.chatStream.scrollHeight;
  return { wrap, body, srcRow };
}

async function sendMessage(overridePrompt = "") {
  const prompt = (overridePrompt || els.promptInput.value).trim();
  if (!prompt || activeAbort) return;

  els.promptInput.value = "";
  els.promptInput.style.height = "auto";
  appendUserMessage(prompt);

  const attached = [...pinnedAttachments];
  const sourcePills = [];

  if (autoIncludeActiveTab && activeTabMeta && !activeTabMeta.blocked) {
    try {
      const livePage = await extractActiveTab();
      const dup = attached.some((p) => p.url === livePage.url && Boolean(p.selection) === Boolean(livePage.selection));
      if (!dup) attached.unshift(livePage);
    } catch {
      // Skip if protected/non-scriptable
    }
  }

  for (const item of attached) {
    const isRed = item.kind === "reddit" || (item.subtitle || "").startsWith("r/");
    sourcePills.push({
      label: item.selection ? `Quote · ${item.subtitle || item.title.slice(0, 22)}` : (item.subtitle || item.domain || item.title.slice(0, 24)),
      reddit: isRed,
    });
  }
  if (els.spaceSelect.value && els.spaceSelect.value !== "all") {
    sourcePills.push({ label: activeSpaceName(), reddit: false });
  }

  const { body: bodyEl, srcRow } = appendAssistantMessage("", []);
  let fullText = "";

  activeAbort = new AbortController();
  els.sendBtn.classList.add("hidden");
  els.stopBtn.classList.remove("hidden");
  els.phaseNote.textContent = "Thinking…";
  els.phaseNote.classList.remove("hidden");

  try {
    const spaceVal = els.spaceSelect.value;
    await streamChat(
      {
        prompt,
        task_id: activeTaskId,
        space_id: spaceVal === "all" ? null : spaceVal,
        mode,
        online: false,
        folded_pages: attached.map((p) => ({
          title: p.title,
          url: p.url,
          kind: p.kind,
          text: p.text,
          selection: p.selection || "",
        })),
        use_space_knowledge: true,
      },
      {
        signal: activeAbort.signal,
        onMeta: (m) => {
          if (m.task_id) activeTaskId = m.task_id;
        },
        onPhase: (p) => {
          if (p.phase) els.phaseNote.textContent = `${p.phase}…`;
        },
        onDelta: (d) => {
          fullText += d.text || "";
          bodyEl.innerHTML = renderSafeMarkdown(fullText);
          els.chatStream.scrollTop = els.chatStream.scrollHeight;
        },
        onDone: (d) => {
          if (d.text && !fullText) {
            bodyEl.innerHTML = renderSafeMarkdown(d.text);
          }
          if (sourcePills.length) {
            srcRow.innerHTML = sourcePills
              .map((s) => `<span class="source-pill ${s.reddit ? "reddit" : ""}">${escapeHtml(s.label)}</span>`)
              .join("");
          }
          els.phaseNote.classList.add("hidden");
        },
        onError: (e) => {
          showToast(e.message || "Jarvis returned an error.", true);
        },
      }
    );
  } catch (err) {
    if (err.name !== "AbortError") {
      bodyEl.innerHTML = renderSafeMarkdown(`*${err.message}*`);
      showToast(err.message, true);
    }
  } finally {
    activeAbort = null;
    els.sendBtn.classList.remove("hidden");
    els.stopBtn.classList.add("hidden");
    els.phaseNote.classList.add("hidden");
  }
}

async function openHistory() {
  els.menuPanel.classList.add("hidden");
  els.historyPanel.classList.toggle("hidden");
  if (els.historyPanel.classList.contains("hidden")) return;
  els.historyList.innerHTML = `<div class="pref-sub">Loading…</div>`;
  try {
    const res = await bridgeFetch("/v1/conversations");
    const convs = res.conversations || [];
    if (!convs.length) {
      els.historyList.innerHTML = `<div class="pref-sub">No recent conversations yet.</div>`;
      return;
    }
    els.historyList.innerHTML = convs
      .slice(0, 18)
      .map(
        (c) =>
          `<button class="history-item ${c.id === activeTaskId ? "active" : ""}" data-task="${c.id}">${escapeHtml(c.goal || `Conversation #${c.id}`)}</button>`
      )
      .join("");
    els.historyList.querySelectorAll(".history-item").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await loadConversation(Number(btn.dataset.task));
        els.historyPanel.classList.add("hidden");
      });
    });
  } catch (err) {
    els.historyList.innerHTML = `<div class="pref-sub">${escapeHtml(err.message)}</div>`;
  }
}

async function loadConversation(taskId) {
  try {
    const res = await bridgeFetch(`/v1/conversations/${taskId}/turns`);
    activeTaskId = taskId;
    els.chatStream.querySelectorAll(".msg-user-row, .msg-assistant").forEach((n) => n.remove());
    const turns = res.turns || [];
    if (!turns.length) {
      els.welcomeView.classList.remove("hidden");
      return;
    }
    els.welcomeView.classList.add("hidden");
    for (const t of turns) {
      if (t.user) appendUserMessage(t.user);
      if (t.assistant) appendAssistantMessage(t.assistant);
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

async function refreshBridgeState() {
  const settings = await getSettings();
  els.portInput.value = settings.bridgePort;
  els.tokenInput.value = settings.bridgeToken;
  els.pairCmd.textContent = `py -3.11 -m jarvis bridge pair --extension-id ${chrome.runtime.id}`;

  if (!settings.bridgeToken) {
    setStatus(false, "Unpaired — paste token below");
    els.menuPanel.classList.remove("hidden");
    return;
  }
  try {
    const [health, spacesRes] = await Promise.all([
      bridgeFetch("/v1/health"),
      bridgeFetch("/v1/spaces"),
    ]);
    const devTag = health.dev_bridge?.connected ? " · Dev Bridge live" : "";
    setStatus(true, `Connected · ${health.model || "Jarvis"}${devTag}`);
    refreshDevBridgeUi();
    spaces = spacesRes.spaces || [];
    els.spaceSelect.innerHTML = [
      `<option value="all">All Spaces</option>`,
      ...spaces.map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`),
    ].join("");
    els.spaceSelect.value = settings.activeSpaceId || "all";
    els.menuPanel.classList.add("hidden");
    renderContextStrip();
    renderWelcomeLenses();
  } catch (err) {
    setStatus(false, err.code === "unauthorized" ? "Invalid token" : "Jarvis offline");
    if (err.code === "unauthorized") {
      els.menuPanel.classList.remove("hidden");
      els.settingsMsg.textContent = err.message;
    }
  }
}

// Event listeners
els.historyBtn.addEventListener("click", openHistory);
els.closeHistoryBtn.addEventListener("click", () => els.historyPanel.classList.add("hidden"));

els.menuBtn.addEventListener("click", () => {
  els.historyPanel.classList.add("hidden");
  els.menuPanel.classList.toggle("hidden");
});
els.closeMenuBtn.addEventListener("click", () => els.menuPanel.classList.add("hidden"));

els.modeFastBtn.addEventListener("click", () => {
  mode = "fast";
  els.modeFastBtn.classList.add("active");
  els.modeDeepBtn.classList.remove("active");
});
els.modeDeepBtn.addEventListener("click", () => {
  mode = "thinking";
  els.modeDeepBtn.classList.add("active");
  els.modeFastBtn.classList.remove("active");
});

function refreshDevBridgeUi() {
  chrome.runtime.sendMessage({ type: "GET_DEV_BRIDGE_STATUS" }, (res) => {
    if (!res?.ok) return;
    const enabled = Boolean(res.enabled);
    els.devBridgeOnBtn?.classList.toggle("active", enabled);
    els.devBridgeOffBtn?.classList.toggle("active", !enabled);
    if (els.devBridgeSub) {
      els.devBridgeSub.textContent = !res.paired
        ? "Pair Jarvis first to enable Dev Bridge"
        : enabled
          ? (res.polling ? "Active — coding agent can inspect open tabs & localhost" : "Enabled — waiting for Jarvis")
          : "Paused — coding agent cannot inspect Chrome tabs";
    }
  });
}

function setDevBridge(enabled) {
  chrome.runtime.sendMessage({ type: "SET_DEV_BRIDGE_ENABLED", enabled: Boolean(enabled) }, () => {
    refreshDevBridgeUi();
    showToast(enabled ? "Chrome Dev Bridge enabled" : "Chrome Dev Bridge paused");
  });
}

els.devBridgeOnBtn?.addEventListener("click", () => setDevBridge(true));
els.devBridgeOffBtn?.addEventListener("click", () => setDevBridge(false));

els.spaceSelect.addEventListener("change", async () => {
  await saveSettings({ activeSpaceId: els.spaceSelect.value });
  renderContextStrip();
  renderWelcomeLenses();
});

els.newChatBtn.addEventListener("click", () => {
  activeTaskId = null;
  pinnedAttachments = [];
  els.chatStream.querySelectorAll(".msg-user-row, .msg-assistant").forEach((n) => n.remove());
  els.welcomeView.classList.remove("hidden");
  renderContextStrip();
  renderWelcomeLenses();
});

els.saveBoardBtn.addEventListener("click", saveActiveTabToBoard);
els.sendBtn.addEventListener("click", () => sendMessage());
els.stopBtn.addEventListener("click", () => activeAbort?.abort());

els.promptInput.addEventListener("input", () => {
  els.promptInput.style.height = "auto";
  els.promptInput.style.height = `${Math.min(130, els.promptInput.scrollHeight)}px`;
});

els.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

els.copyCmdBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(els.pairCmd.textContent);
  els.copyCmdBtn.textContent = "Copied";
  setTimeout(() => { els.copyCmdBtn.textContent = "Copy"; }, 1400);
});

els.saveSettingsBtn.addEventListener("click", async () => {
  const port = Number(els.portInput.value) || 17420;
  const token = els.tokenInput.value.trim();
  await saveSettings({ bridgePort: port, bridgeToken: token });
  els.settingsMsg.textContent = "Connecting…";
  await refreshBridgeState();
});

// Live updates from background.js (tab switching & Ctrl+Shift+F selection folds)
chrome.runtime.onMessage.addListener((msg) => {
  if (msg?.type === "ACTIVE_TAB_CHANGED") {
    activeTabMeta = msg.meta;
    refreshConsoleErrors();
    renderContextStrip();
    if (!els.welcomeView.classList.contains("hidden")) {
      renderWelcomeLenses();
    }
  } else if (msg?.type === "FOLD_READY" && msg.payload) {
    pinnedAttachments.push(msg.payload);
    renderContextStrip();
    showToast(`Attached: ${msg.payload.title.slice(0, 36)}`);
    els.promptInput.focus();
  } else if (msg?.type === "FOLD_ERROR") {
    showToast(msg.error || "Could not read page.", true);
  }
});

async function consumePendingSession() {
  const { pendingFold, pendingPrompt } = await chrome.storage.session.get(["pendingFold", "pendingPrompt"]);
  if (pendingFold && Date.now() - pendingFold.ts < 15000) {
    pinnedAttachments.push(pendingFold);
    renderContextStrip();
    await chrome.storage.session.remove("pendingFold");
  }
  if (pendingPrompt && Date.now() - pendingPrompt.ts < 15000) {
    if (pendingPrompt.taskId) activeTaskId = pendingPrompt.taskId;
    await chrome.storage.session.remove("pendingPrompt");
    if (pendingPrompt.autoSend) {
      sendMessage(pendingPrompt.text);
    } else {
      els.promptInput.value = pendingPrompt.text;
      els.promptInput.focus();
    }
  }
}

setInterval(refreshConsoleErrors, CONSOLE_POLL_MS);

Promise.all([refreshBridgeState(), refreshActiveTabMeta()]).then(consumePendingSession);
