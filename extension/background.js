import {
  bridgeFetch,
  getSettings,
  isDevInspectableUrl,
  isLocalDevUrl,
  isSensitiveUrl,
  listConsoleErrors,
} from "./shared/api.js";

chrome.runtime.onInstalled.addListener(() => {
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: "jarvis-fold-selection",
      title: "Ask Jarvis about selection",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: "jarvis-pin-page",
      title: "Save page to Jarvis Board",
      contexts: ["page"],
    });
  });
});

async function buildTabMeta(tab) {
  if (!tab || !tab.url) return null;
  const { denylist } = await getSettings();
  const blocked = Boolean(tab.incognito) || isSensitiveUrl(tab.url, denylist);
  let domain = "";
  let isReddit = false;
  let subreddit = "";
  try {
    const parsed = new URL(tab.url);
    domain = parsed.hostname.toLowerCase().replace(/^www\./, "");
    isReddit = domain === "reddit.com" || domain.endsWith(".reddit.com");
    if (isReddit) {
      const m = parsed.pathname.match(/\/r\/([^/]+)/i);
      if (m) subreddit = `r/${m[1]}`;
    }
  } catch {
    // Non-URL
  }
  return {
    id: tab.id,
    windowId: tab.windowId,
    title: (tab.title || domain || "New Tab").trim(),
    url: tab.url,
    favIconUrl: tab.favIconUrl || "",
    domain,
    isReddit,
    subreddit,
    blocked,
    isLocalDev: !tab.incognito && isLocalDevUrl(tab.url, denylist),
  };
}

/** Console errors of the open localhost page. Empty for any other page, and while the Dev Bridge is paused. */
async function readConsoleErrors() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const { denylist, devBridgeEnabled } = await getSettings();
  if (!tab?.id || tab.incognito || !devBridgeEnabled || !isLocalDevUrl(tab.url, denylist)) {
    return { url: "", errors: [] };
  }
  const results = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    world: "MAIN",
    func: () => {
      const state = window.__jarvisDevState;
      return state ? { consoleErrors: state.consoleErrors, pageErrors: state.pageErrors } : null;
    },
  });
  return { url: tab.url, errors: listConsoleErrors(results?.[0]?.result) };
}

async function broadcastActiveTab(windowId) {
  try {
    const query = windowId !== undefined ? { active: true, windowId } : { active: true, currentWindow: true };
    const [tab] = await chrome.tabs.query(query);
    if (!tab) return;
    const meta = await buildTabMeta(tab);
    if (meta) {
      chrome.runtime.sendMessage({ type: "ACTIVE_TAB_CHANGED", meta }).catch(() => {});
    }
  } catch {
    // No listeners open
  }
}

chrome.tabs.onActivated.addListener((info) => {
  broadcastActiveTab(info.windowId);
});

chrome.tabs.onUpdated.addListener((_tabId, changeInfo, tab) => {
  if (tab.active && (changeInfo.status === "complete" || changeInfo.title)) {
    broadcastActiveTab(tab.windowId);
  }
});

async function extractTab(tabId) {
  const tab = await chrome.tabs.get(tabId);
  if (!tab || tab.incognito) {
    throw new Error("Incognito tabs are never read by Jarvis.");
  }
  const { denylist } = await getSettings();
  if (isSensitiveUrl(tab.url, denylist)) {
    throw new Error("This page is protected and skipped by Jarvis.");
  }
  const results = await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content/extract.js"],
  });
  const extracted = results?.[0]?.result;
  if (!extracted || (!extracted.text && !extracted.selection)) {
    throw new Error("Could not extract readable text from this page.");
  }
  return { ...extracted, tabId };
}

async function queueFoldAndOpen(tab, selectionOverride = "") {
  try {
    const extracted = await extractTab(tab.id);
    if (selectionOverride) {
      extracted.selection = selectionOverride;
      extracted.kind = "selection";
    }
    await chrome.storage.session.set({ pendingFold: { ...extracted, ts: Date.now() } });
    if (tab.windowId !== undefined) {
      await chrome.sidePanel.open({ windowId: tab.windowId }).catch(() => {});
    }
    chrome.runtime.sendMessage({ type: "FOLD_READY", payload: extracted }).catch(() => {});
  } catch (err) {
    chrome.runtime.sendMessage({ type: "FOLD_ERROR", error: err.message }).catch(() => {});
  }
}

chrome.commands.onCommand.addListener(async (command) => {
  if (command !== "fold-active-page") return;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.id) {
    await queueFoldAndOpen(tab);
  }
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (!tab?.id) return;
  if (info.menuItemId === "jarvis-fold-selection") {
    await queueFoldAndOpen(tab, info.selectionText || "");
  } else if (info.menuItemId === "jarvis-pin-page") {
    try {
      const extracted = await extractTab(tab.id);
      const { activeSpaceId } = await getSettings();
      await bridgeFetch("/v1/cards", {
        method: "POST",
        body: {
          space_id: activeSpaceId === "all" ? null : activeSpaceId,
          kind: extracted.kind === "reddit" ? "reddit" : "web",
          title: extracted.title,
          subtitle: extracted.subtitle || extracted.domain,
          summary_md: (extracted.selection || extracted.text).slice(0, 600),
          source_url: extracted.url,
          thumbnail_url: extracted.thumbnail_url || "",
          snapshot: {
            url: extracted.url,
            title: extracted.title,
            kind: extracted.kind,
            text: extracted.text,
            selection: extracted.selection || "",
          },
        },
      });
    } catch {
      // Unpaired or offline
    }
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "GET_ACTIVE_TAB_META") {
    (async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      const meta = tab ? await buildTabMeta(tab) : null;
      sendResponse({ ok: true, meta });
    })();
    return true;
  }

  if (msg?.type === "GET_CONSOLE_ERRORS") {
    readConsoleErrors()
      .then((data) => sendResponse({ ok: true, ...data }))
      .catch(() => sendResponse({ ok: true, url: "", errors: [] })); // The page is loading or was closed.
    return true;
  }

  if (msg?.type === "EXTRACT_ACTIVE_TAB") {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab?.id) throw new Error("No active tab found.");
        const extracted = await extractTab(tab.id);
        sendResponse({ ok: true, data: extracted });
      } catch (err) {
        sendResponse({ ok: false, error: err.message || "Extraction failed." });
      }
    })();
    return true;
  }

  if (msg?.type === "FOCUS_TAB") {
    (async () => {
      try {
        if (typeof msg.tabId === "number") {
          await chrome.tabs.update(msg.tabId, { active: true });
        }
        sendResponse({ ok: true });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (msg?.type === "OPEN_SIDEPANEL") {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (msg.pendingFold) {
          await chrome.storage.session.set({ pendingFold: { ...msg.pendingFold, ts: Date.now() } });
        }
        if (msg.pendingPrompt) {
          await chrome.storage.session.set({
            pendingPrompt: {
              text: msg.pendingPrompt,
              taskId: msg.pendingTaskId || null,
              autoSend: Boolean(msg.autoSend),
              ts: Date.now(),
            },
          });
        }
        if (tab?.windowId !== undefined) {
          await chrome.sidePanel.open({ windowId: tab.windowId });
        }
        sendResponse({ ok: true });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (msg?.type === "EXTRACT_TABS") {
    (async () => {
      const ids = Array.isArray(msg.tabIds) ? msg.tabIds : [];
      const extracted = [];
      const failed = [];
      for (const tabId of ids.slice(0, 12)) {
        try {
          extracted.push(await extractTab(tabId));
        } catch (err) {
          failed.push({ tabId, error: err.message || "Skipped" });
        }
      }
      sendResponse({ ok: true, extracted, failed });
    })();
    return true;
  }

  if (msg?.type === "CLOSE_TABS") {
    (async () => {
      try {
        const ids = Array.isArray(msg.tabIds) ? msg.tabIds.filter((id) => typeof id === "number") : [];
        if (ids.length) {
          await chrome.tabs.remove(ids);
        }
        sendResponse({ ok: true });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (msg?.type === "LIST_OPEN_TABS") {
    (async () => {
      const tabs = await chrome.tabs.query({ currentWindow: true });
      const { denylist } = await getSettings();
      const safe = tabs
        .filter((t) => !t.incognito && t.url && !isSensitiveUrl(t.url, denylist))
        .map((t) => ({
          id: t.id,
          title: t.title || t.url,
          url: t.url,
          favIconUrl: t.favIconUrl || "",
          active: Boolean(t.active),
        }));
      sendResponse({ ok: true, tabs: safe });
    })();
    return true;
  }

  if (msg?.type === "GET_DEV_BRIDGE_STATUS") {
    (async () => {
      const { devBridgeEnabled, bridgeToken } = await getSettings();
      sendResponse({
        ok: true,
        enabled: Boolean(devBridgeEnabled),
        paired: Boolean(bridgeToken),
        polling: devBridgePolling,
      });
    })();
    return true;
  }

  if (msg?.type === "SET_DEV_BRIDGE_ENABLED") {
    (async () => {
      const enabled = Boolean(msg.enabled);
      await chrome.storage.local.set({ devBridgeEnabled: enabled });
      if (enabled) {
        startDevBridgePoller();
      }
      sendResponse({ ok: true, enabled });
    })();
    return true;
  }
});

// --- Bidirectional Chrome Dev Bridge Poller (Phase 3) ---

let devBridgePolling = false;
const DEV_BRIDGE_ALARM = "jarvis-dev-bridge-keepalive";

async function resolveDevTab(tabId, approvedOrigin = "") {
  let tab = null;
  if (typeof tabId === "number") {
    tab = await chrome.tabs.get(tabId);
  } else {
    const [active] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    tab = active || null;
  }
  if (!tab || !tab.id) {
    throw new Error("No target Chrome tab found.");
  }
  if (tab.incognito) {
    throw new Error("Incognito tabs are never inspected by Jarvis.");
  }
  const { denylist } = await getSettings();
  if (!isDevInspectableUrl(tab.url, denylist)) {
    throw new Error("This page is protected or non-HTTP and cannot be inspected by Jarvis Dev Bridge.");
  }
  if (approvedOrigin && new URL(tab.url).origin !== approvedOrigin) {
    throw new Error("The tab moved to another site after this action was approved. Nothing was done.");
  }
  return tab;
}

async function waitForTabComplete(tabId, timeoutMs = 6000) {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      chrome.tabs.onUpdated.removeListener(listener);
      clearTimeout(timer);
      resolve();
    };
    const listener = (updatedId, info) => {
      if (updatedId === tabId && info.status === "complete") {
        finish();
      }
    };
    const timer = setTimeout(finish, timeoutMs);
    chrome.tabs.onUpdated.addListener(listener);
  });
}

async function handleDevBridgeCommand(cmd) {
  const { action, params = {} } = cmd;
  if (action === "list_tabs") {
    const tabs = await chrome.tabs.query({});
    const [current] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    const { denylist } = await getSettings();
    const visible = tabs
      .filter((t) => !t.incognito && t.url && isDevInspectableUrl(t.url, denylist))
      .map((t) => ({
        id: t.id,
        window_id: t.windowId,
        title: (t.title || t.url || "").slice(0, 200),
        url: t.url,
        active: Boolean(t.active),
        current: t.id === current?.id,
      }));
    return { tabs: visible.slice(0, 40), count: visible.length };
  }

  // What a click or typing would reach, so the user can approve it by name.
  if (action === "describe_target") {
    const tab = await resolveDevTab(params.tab_id);
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content/dev_inspect.js"],
      world: "MAIN",
    });
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      world: "MAIN",
      func: (sel) => window.__jarvisDevDescribe(sel),
      args: [String(params.selector || "")],
    });
    const found = results?.[0]?.result;
    if (!found) {
      throw new Error(`No element matched selector: ${params.selector}`);
    }
    return { ...found, tab_id: tab.id, url: tab.url };
  }

  if (action === "inspect_tab") {
    const tab = await resolveDevTab(params.tab_id, params.origin);
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content/dev_inspect.js"],
      world: "MAIN",
    });
    const selector = typeof params.selector === "string" ? params.selector : "";
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      world: "MAIN",
      func: (sel) => (typeof window.__jarvisRunDevInspect === "function" ? window.__jarvisRunDevInspect(sel) : null),
      args: [selector],
    });
    const inspected = results?.[0]?.result;
    if (!inspected) {
      throw new Error("Could not inspect DOM on this tab.");
    }
    return { tab_id: tab.id, ...inspected };
  }

  if (action === "capture_tab_screenshot") {
    const tab = await resolveDevTab(params.tab_id, params.origin);
    if (!tab.active) {
      await chrome.tabs.update(tab.id, { active: true });
    }
    const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
    const prefix = "data:image/png;base64,";
    if (!dataUrl || !dataUrl.startsWith(prefix)) {
      throw new Error("Chrome returned an unexpected screenshot format.");
    }
    return {
      tab_id: tab.id,
      url: tab.url,
      title: tab.title || "",
      png_base64: dataUrl.slice(prefix.length),
    };
  }

  if (action === "reload_tab") {
    const tab = await resolveDevTab(params.tab_id);
    const waiter = waitForTabComplete(tab.id, 6000);
    await chrome.tabs.reload(tab.id, { bypassCache: Boolean(params.bypass_cache) });
    await waiter;
    const updated = await chrome.tabs.get(tab.id);
    return { tab_id: tab.id, url: updated.url || tab.url, title: updated.title || "", reloaded: true };
  }

  if (action === "browser_navigate") {
    const targetUrl = String(params.url || "").trim();
    const { denylist } = await getSettings();
    if (!isDevInspectableUrl(targetUrl, denylist)) {
      throw new Error("Target URL is protected or non-HTTP and cannot be navigated to by Jarvis Dev Bridge.");
    }
    const tab = await resolveDevTab(params.tab_id);
    const waiter = waitForTabComplete(tab.id, 8000);
    await chrome.tabs.update(tab.id, { url: targetUrl });
    await waiter;
    const updated = await chrome.tabs.get(tab.id);
    return { tab_id: tab.id, url: updated.url || targetUrl, title: updated.title || "", navigated: true };
  }

  if (action === "browser_click") {
    const tab = await resolveDevTab(params.tab_id, params.origin);
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content/dev_inspect.js"],
      world: "MAIN",
    });
    const selector = String(params.selector || "");
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      world: "MAIN",
      func: (sel, label) => window.__jarvisDevClick(sel, label),
      args: [selector, typeof params.label === "string" ? params.label : null],
    });
    if (!results?.[0]?.result) {
      throw new Error("Nothing was clicked. The element is gone or changed after it was approved.");
    }
    return { tab_id: tab.id, ...results[0].result };
  }

  if (action === "browser_type") {
    const tab = await resolveDevTab(params.tab_id, params.origin);
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content/dev_inspect.js"],
      world: "MAIN",
    });
    const selector = String(params.selector || "");
    const text = String(params.text ?? "");
    const clear = params.clear !== false;
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      world: "MAIN",
      func: (sel, val, clr) => window.__jarvisDevType(sel, val, clr),
      args: [selector, text, clear],
    });
    if (!results?.[0]?.result) {
      throw new Error("Nothing was typed. No editable element matched the selector.");
    }
    return { tab_id: tab.id, ...results[0].result };
  }

  throw new Error(`Unsupported Dev Bridge action: ${action}`);
}

async function pollDevBridgeLoop() {
  if (devBridgePolling) return;
  devBridgePolling = true;
  let backoffMs = 1500;
  try {
    while (true) {
      const { bridgeToken, devBridgeEnabled } = await getSettings();
      if (!bridgeToken || !devBridgeEnabled) {
        return;
      }
      let nextResp;
      try {
        nextResp = await bridgeFetch("/v1/dev/commands/next?wait=15", { method: "GET" });
        backoffMs = 1500;
      } catch (err) {
        if (err?.code === "unpaired" || err?.code === "unauthorized") {
          return;
        }
        await new Promise((r) => setTimeout(r, backoffMs));
        backoffMs = Math.min(15000, backoffMs * 2);
        continue;
      }
      const cmd = nextResp?.command;
      if (!cmd || !cmd.id) {
        continue;
      }
      let ok = false;
      let data = {};
      let error = "";
      try {
        data = await handleDevBridgeCommand(cmd);
        ok = true;
      } catch (err) {
        error = err?.message || "Dev Bridge command failed.";
      }
      try {
        await bridgeFetch(`/v1/dev/commands/${cmd.id}/result`, {
          method: "POST",
          body: { ok, data, error },
        });
      } catch {
        // Bridge restarted mid-command; next poll will resync.
      }
    }
  } finally {
    devBridgePolling = false;
  }
}

function startDevBridgePoller() {
  chrome.alarms.create(DEV_BRIDGE_ALARM, { periodInMinutes: 1 });
  pollDevBridgeLoop().catch(() => {});
}

chrome.runtime.onStartup.addListener(() => startDevBridgePoller());
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === DEV_BRIDGE_ALARM) {
    pollDevBridgeLoop().catch(() => {});
  }
});
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && (changes.bridgeToken || changes.devBridgeEnabled)) {
    startDevBridgePoller();
  }
});
startDevBridgePoller();
