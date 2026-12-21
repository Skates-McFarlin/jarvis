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
  spaceSelect: document.getElementById("spaceSelect"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  newChatBtn: document.getElementById("newChatBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  settingsPanel: document.getElementById("settingsPanel"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  pairCmd: document.getElementById("pairCmd"),
  copyCmdBtn: document.getElementById("copyCmdBtn"),
  portInput: document.getElementById("portInput"),
  tokenInput: document.getElementById("tokenInput"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  settingsMsg: document.getElementById("settingsMsg"),
  foldBtn: document.getElementById("foldBtn"),
  pinBtn: document.getElementById("pinBtn"),
  liveToggleBtn: document.getElementById("liveToggleBtn"),
  liveDot: document.getElementById("liveDot"),
  modeSelect: document.getElementById("modeSelect"),
  toastBanner: document.getElementById("toastBanner"),
  chatStream: document.getElementById("chatStream"),
  emptyState: document.getElementById("emptyState"),
  chipsRow: document.getElementById("chipsRow"),
  promptInput: document.getElementById("promptInput"),
  phaseLabel: document.getElementById("phaseLabel"),
  sendBtn: document.getElementById("sendBtn"),
  stopBtn: document.getElementById("stopBtn"),
};

let activeTaskId = null;
let liveLinked = false;
let foldedPages = [];
let activeAbort = null;

function showToast(msg, isError = false) {
  els.toastBanner.textContent = msg;
  els.toastBanner.classList.toggle("error", isError);
  els.toastBanner.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toastBanner.classList.add("hidden"), 4200);
}

function setStatus(online, label) {
  els.statusDot.className = `pill-dot ${online ? "online" : "offline"}`;
  els.statusText.textContent = label;
}

function renderChips() {
  if (!foldedPages.length) {
    els.chipsRow.classList.add("hidden");
    els.chipsRow.innerHTML = "";
    return;
  }
  els.chipsRow.classList.remove("hidden");
  els.chipsRow.innerHTML = foldedPages
    .map((page, idx) => {
      const tok = estimateTokens(page.selection || page.text);
      const isReddit = page.kind === "reddit" || (page.subtitle || "").startsWith("r/");
      const prefix = page.selection ? "Selection · " : isReddit ? `${page.subtitle} · ` : "";
      return `
        <span class="fold-chip ${isReddit ? "reddit" : ""}" title="${escapeHtml(page.url || page.title)}">
          <span class="fold-chip-title">${escapeHtml(prefix + page.title)}</span>
          <span class="fold-chip-tok">${formatTokens(tok)}</span>
          <button class="fold-chip-x" data-idx="${idx}" title="Remove">×</button>
        </span>`;
    })
    .join("");
  els.chipsRow.querySelectorAll(".fold-chip-x").forEach((btn) => {
    btn.addEventListener("click", () => {
      foldedPages.splice(Number(btn.dataset.idx), 1);
      renderChips();
    });
  });
}

function addFoldedPage(page) {
  const existingIdx = foldedPages.findIndex((p) => p.url === page.url && Boolean(p.selection) === Boolean(page.selection));
  if (existingIdx >= 0) {
    foldedPages[existingIdx] = page;
  } else {
    foldedPages.push(page);
  }
  renderChips();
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

async function refreshBridgeState() {
  const settings = await getSettings();
  els.portInput.value = settings.bridgePort;
  els.tokenInput.value = settings.bridgeToken;
  const extId = chrome.runtime.id;
  els.pairCmd.textContent = `py -3.11 -m jarvis bridge pair --extension-id ${extId}`;

  if (!settings.bridgeToken) {
    setStatus(false, "Unpaired");
    els.settingsPanel.classList.remove("hidden");
    return;
  }
  try {
    const [health, spacesRes] = await Promise.all([
      bridgeFetch("/v1/health"),
      bridgeFetch("/v1/spaces"),
    ]);
    setStatus(true, health.model ? `${health.model}` : "Connected");
    const spaces = spacesRes.spaces || [];
    els.spaceSelect.innerHTML = [
      `<option value="all">All Spaces</option>`,
      ...spaces.map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`),
    ].join("");
    els.spaceSelect.value = settings.activeSpaceId || "all";
    els.settingsPanel.classList.add("hidden");
  } catch (err) {
    setStatus(false, err.code === "unauthorized" ? "Auth Error" : "Offline");
    if (err.code === "unauthorized") {
      els.settingsPanel.classList.remove("hidden");
      els.settingsMsg.textContent = err.message;
    }
  }
}

function appendMessage(role, content, meta = "") {
  els.emptyState.classList.add("hidden");
  const wrap = document.createElement("div");
  wrap.className = "msg";
  if (role === "user") {
    const bubble = document.createElement("div");
    bubble.className = "msg-user";
    bubble.textContent = content;
    wrap.appendChild(bubble);
  } else {
    const bubble = document.createElement("div");
    bubble.className = "msg-assistant";
    if (meta) {
      const m = document.createElement("div");
      m.className = "msg-meta";
      m.textContent = meta;
      bubble.appendChild(m);
    }
    const body = document.createElement("div");
    body.className = "msg-body";
    body.innerHTML = renderSafeMarkdown(content);
    bubble.appendChild(body);
    wrap.appendChild(bubble);
  }
  els.chatStream.appendChild(wrap);
  els.chatStream.scrollTop = els.chatStream.scrollHeight;
  return wrap;
}

async function sendMessage(overridePrompt = "") {
  const prompt = (overridePrompt || els.promptInput.value).trim();
  if (!prompt || activeAbort) return;

  if (liveLinked) {
    try {
      const activePage = await extractActiveTab();
      addFoldedPage(activePage);
    } catch {
      // Skip silently if current tab is chrome:// or protected.
    }
  }

  els.promptInput.value = "";
  appendMessage("user", prompt);

  const attached = foldedPages.map((p) => ({
    title: p.title,
    url: p.url,
    kind: p.kind,
    text: p.text,
    selection: p.selection || "",
  }));

  const assistantWrap = appendMessage(
    "assistant",
    "",
    attached.length ? `Jarvis · ${attached.length} folded source${attached.length > 1 ? "s" : ""} (isolated)` : "Jarvis"
  );
  const bodyEl = assistantWrap.querySelector(".msg-body");
  let fullText = "";

  activeAbort = new AbortController();
  els.sendBtn.disabled = true;
  els.stopBtn.classList.remove("hidden");
  els.phaseLabel.textContent = "Thinking…";

  try {
    const spaceVal = els.spaceSelect.value;
    await streamChat(
      {
        prompt,
        task_id: activeTaskId,
        space_id: spaceVal === "all" ? null : spaceVal,
        mode: els.modeSelect.value,
        online: false,
        folded_pages: attached,
        use_space_knowledge: true,
      },
      {
        signal: activeAbort.signal,
        onMeta: (m) => {
          if (m.task_id) activeTaskId = m.task_id;
        },
        onPhase: (p) => {
          els.phaseLabel.textContent = p.phase || "Working…";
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
          els.phaseLabel.textContent = d.untrusted
            ? "Done · Web content isolated (read-only)"
            : "Done";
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
    els.sendBtn.disabled = false;
    els.stopBtn.classList.add("hidden");
  }
}

// Event bindings
els.foldBtn.addEventListener("click", async () => {
  try {
    const page = await extractActiveTab();
    addFoldedPage(page);
    showToast(`Folded: ${page.title.slice(0, 48)}`);
    els.promptInput.focus();
  } catch (err) {
    showToast(err.message, true);
  }
});

els.pinBtn.addEventListener("click", async () => {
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
    showToast("Pinned to your Jarvis Board.");
  } catch (err) {
    showToast(err.message, true);
  }
});

els.liveToggleBtn.addEventListener("click", () => {
  liveLinked = !liveLinked;
  els.liveToggleBtn.classList.toggle("active", liveLinked);
  els.liveDot.className = `pill-dot ${liveLinked ? "online" : ""}`;
});

els.spaceSelect.addEventListener("change", async () => {
  await saveSettings({ activeSpaceId: els.spaceSelect.value });
});

els.newChatBtn.addEventListener("click", () => {
  activeTaskId = null;
  foldedPages = [];
  renderChips();
  els.chatStream.querySelectorAll(".msg").forEach((n) => n.remove());
  els.emptyState.classList.remove("hidden");
  els.phaseLabel.textContent = "New conversation · Read-only";
});

els.settingsBtn.addEventListener("click", () => {
  els.settingsPanel.classList.toggle("hidden");
});
els.closeSettingsBtn.addEventListener("click", () => {
  els.settingsPanel.classList.add("hidden");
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

els.sendBtn.addEventListener("click", () => sendMessage());
els.stopBtn.addEventListener("click", () => activeAbort?.abort());

els.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

document.querySelectorAll(".starter-chip").forEach((chip) => {
  chip.addEventListener("click", async () => {
    if (!foldedPages.length) {
      try {
        addFoldedPage(await extractActiveTab());
      } catch {
        // Proceed even if active tab isn't foldable.
      }
    }
    sendMessage(chip.dataset.prompt);
  });
});

// Listen for Ctrl+Shift+F or Board "Fold to Chat" handoffs
chrome.runtime.onMessage.addListener((msg) => {
  if (msg?.type === "FOLD_READY" && msg.payload) {
    addFoldedPage(msg.payload);
    showToast(`Folded: ${msg.payload.title.slice(0, 48)}`);
    els.promptInput.focus();
  } else if (msg?.type === "FOLD_ERROR") {
    showToast(msg.error || "Could not fold page.", true);
  }
});

async function consumePendingSession() {
  const { pendingFold, pendingPrompt } = await chrome.storage.session.get(["pendingFold", "pendingPrompt"]);
  if (pendingFold && Date.now() - pendingFold.ts < 15000) {
    addFoldedPage(pendingFold);
    await chrome.storage.session.remove("pendingFold");
  }
  if (pendingPrompt && Date.now() - pendingPrompt.ts < 15000) {
    if (pendingPrompt.taskId) {
      activeTaskId = pendingPrompt.taskId;
    }
    await chrome.storage.session.remove("pendingPrompt");
    if (pendingPrompt.autoSend) {
      sendMessage(pendingPrompt.text);
    } else {
      els.promptInput.value = pendingPrompt.text;
      els.promptInput.focus();
    }
  }
}

refreshBridgeState().then(consumePendingSession);
