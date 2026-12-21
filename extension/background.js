import { bridgeFetch, getSettings, isSensitiveUrl } from "./shared/api.js";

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
  };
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
});
