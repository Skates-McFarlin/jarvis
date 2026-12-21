import { bridgeFetch, getSettings, isSensitiveUrl } from "./shared/api.js";

chrome.runtime.onInstalled.addListener(() => {
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: "jarvis-fold-selection",
      title: "Fold Selection to Jarvis",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: "jarvis-pin-page",
      title: "Pin Page to Jarvis Board",
      contexts: ["page"],
    });
  });
});

async function extractTab(tabId) {
  const tab = await chrome.tabs.get(tabId);
  if (!tab || tab.incognito) {
    throw new Error("Incognito tabs are never read by Jarvis.");
  }
  const { denylist } = await getSettings();
  if (isSensitiveUrl(tab.url, denylist)) {
    throw new Error("This page is on Jarvis's sensitive/protected domain blocklist.");
  }
  const results = await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content/extract.js"],
  });
  const extracted = results?.[0]?.result;
  if (!extracted || (!extracted.text && !extracted.selection)) {
    throw new Error("Could not extract readable text from this tab.");
  }
  return { ...extracted, tabId };
}

async function queueFoldAndOpen(tab, selectionOverride = "") {
  try {
    const extracted = await extractTab(tab.id);
    if (selectionOverride) {
      extracted.selection = selectionOverride;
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
      // Silently ignore if unpaired; user can pin directly from Side Panel.
    }
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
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

  if (msg?.type === "OPEN_SIDEPANEL") {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (msg.pendingFold) {
          await chrome.storage.session.set({ pendingFold: { ...msg.pendingFold, ts: Date.now() } });
        }
        if (msg.pendingPrompt) {
          await chrome.storage.session.set({
            pendingPrompt: { text: msg.pendingPrompt, taskId: msg.pendingTaskId || null, autoSend: Boolean(msg.autoSend), ts: Date.now() },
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
        .map((t) => ({ id: t.id, title: t.title || t.url, url: t.url, active: Boolean(t.active) }));
      sendResponse({ ok: true, tabs: safe });
    })();
    return true;
  }
});
