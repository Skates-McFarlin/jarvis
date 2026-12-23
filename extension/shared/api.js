/**
 * Shared localhost bridge API client, sensitive-domain guard, and XSS-safe Markdown renderer.
 */

export const DEFAULT_PORT = 17420;

const SENSITIVE_HOST_PATTERNS = [
  /(^|\.)1password\.com$/i,
  /(^|\.)bitwarden\.com$/i,
  /(^|\.)lastpass\.com$/i,
  /(^|\.)dashlane\.com$/i,
  /(^|\.)chase\.com$/i,
  /(^|\.)bankofamerica\.com$/i,
  /(^|\.)wellsfargo\.com$/i,
  /(^|\.)citibank\.com$/i,
  /(^|\.)capitalone\.com$/i,
  /(^|\.)paypal\.com$/i,
  /(^|\.)stripe\.com$/i,
  /(^|\.)accounts\.google\.com$/i,
  /(^|\.)login\.microsoftonline\.com$/i,
  /(^|\.)id\.apple\.com$/i,
];

export function isSensitiveUrl(rawUrl, extraDenylist = []) {
  if (!rawUrl || typeof rawUrl !== "string") return true;
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return true;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return true;
  }
  const host = parsed.hostname.toLowerCase();
  if (host === "127.0.0.1" || host === "localhost" || host === "::1") {
    return true;
  }
  if (SENSITIVE_HOST_PATTERNS.some((rx) => rx.test(host))) {
    return true;
  }
  for (const item of extraDenylist) {
    const clean = String(item || "").trim().toLowerCase();
    if (clean && (host === clean || host.endsWith(`.${clean}`))) {
      return true;
    }
  }
  return false;
}

/**
 * URL guard for Dev Bridge inspection: explicitly allows localhost / 127.0.0.1 dev servers
 * while still blocking non-HTTP schemes, banking/password-manager/auth origins, and user denylist.
 */
export function isDevInspectableUrl(rawUrl, extraDenylist = []) {
  if (!rawUrl || typeof rawUrl !== "string") return false;
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return false;
  }
  const host = parsed.hostname.toLowerCase();
  if (SENSITIVE_HOST_PATTERNS.some((rx) => rx.test(host))) {
    return false;
  }
  for (const item of extraDenylist) {
    const clean = String(item || "").trim().toLowerCase();
    if (clean && (host === clean || host.endsWith(`.${clean}`))) {
      return false;
    }
  }
  return true;
}

/** True for a page served from this computer, where the early hook records console errors. */
export function isLocalDevUrl(rawUrl, extraDenylist = []) {
  if (!isDevInspectableUrl(rawUrl, extraDenylist)) return false;
  return ["localhost", "127.0.0.1"].includes(new URL(rawUrl).hostname.toLowerCase());
}

/** The distinct errors a page logged, oldest first, from the state that content/dev_early_hook.js keeps. */
export function listConsoleErrors(state) {
  const entries = [...(state?.consoleErrors || []), ...(state?.pageErrors || [])].sort((a, b) => (a.ts || 0) - (b.ts || 0));
  const texts = entries.map((e) => {
    const where = e.source ? ` (${e.source}:${e.line || 0}:${e.col || 0})` : "";
    return `${String(e.message || "").trim()}${where}`;
  });
  return [...new Set(texts.filter(Boolean))].slice(-20);
}

export async function getSettings() {
  const stored = await chrome.storage.local.get({
    bridgePort: DEFAULT_PORT,
    bridgeToken: "",
    activeSpaceId: "all",
    denylist: [],
    devBridgeEnabled: true,
  });
  return stored;
}

export async function saveSettings(patch) {
  await chrome.storage.local.set(patch);
}

export async function bridgeFetch(path, { method = "GET", body = undefined, signal = undefined } = {}) {
  const { bridgePort, bridgeToken } = await getSettings();
  if (!bridgeToken) {
    const err = new Error("Not paired with Jarvis yet.");
    err.code = "unpaired";
    throw err;
  }
  const url = `http://127.0.0.1:${bridgePort}${path}`;
  const headers = {
    Authorization: `Bearer ${bridgeToken}`,
  };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  let res;
  try {
    res = await fetch(url, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch {
    const err = new Error("Jarvis is offline. Start Jarvis Desktop or run `python -m jarvis bridge serve`.");
    err.code = "offline";
    throw err;
  }
  if (res.status === 401 || res.status === 403) {
    const data = await res.json().catch(() => ({}));
    const err = new Error(
      data.error === "forbidden_origin"
        ? "This Chrome extension ID is not paired. Run `jarvis bridge pair --extension-id <id>`."
        : "Invalid Jarvis pairing token. Update it in Settings."
    );
    err.code = "unauthorized";
    throw err;
  }
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    const err = new Error(data.error || `Jarvis bridge error (${res.status})`);
    err.code = "http_error";
    throw err;
  }
  return res.json();
}

export async function streamChat(payload, { onMeta, onPhase, onDelta, onLinks, onDone, onError, signal } = {}) {
  const { bridgePort, bridgeToken } = await getSettings();
  if (!bridgeToken) {
    throw new Error("Not paired with Jarvis yet.");
  }
  const res = await fetch(`http://127.0.0.1:${bridgePort}/v1/chat/stream`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${bridgeToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || `Stream failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let eventName = "message";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      eventName = "message";
      const dataLines = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;
      let parsed;
      try {
        parsed = JSON.parse(dataLines.join("\n"));
      } catch {
        continue;
      }
      if (eventName === "meta") onMeta?.(parsed);
      else if (eventName === "phase") onPhase?.(parsed);
      else if (eventName === "delta") onDelta?.(parsed);
      else if (eventName === "links") onLinks?.(parsed);
      else if (eventName === "done") onDone?.(parsed);
      else if (eventName === "error") onError?.(parsed);
    }
  }
}

export function estimateTokens(text) {
  const clean = String(text || "").trim();
  if (!clean) return 0;
  return Math.max(1, Math.ceil(clean.length / 4));
}

export function formatTokens(count) {
  if (count >= 1000) return `${(count / 1000).toFixed(1)}k tok`;
  return `${count} tok`;
}

export function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * Minimal XSS-safe Markdown renderer (never allows raw HTML; only safe http/https links).
 */
export function renderSafeMarkdown(raw) {
  const text = String(raw || "");
  const codeBlocks = [];
  const withPlaceholders = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre class="md-pre"><code>${escapeHtml(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  const lines = withPlaceholders.split("\n");
  const out = [];
  let inList = false;

  const inline = (line) => {
    let s = escapeHtml(line);
    s = s.replace(/`([^`]+)`/g, '<code class="md-code">$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    return s;
  };

  for (const line of lines) {
    const codeMatch = line.trim().match(/^@@CODEBLOCK_(\d+)@@$/);
    if (codeMatch) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(codeBlocks[Number(codeMatch[1])]);
      continue;
    }
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    if (bullet) {
      if (!inList) { out.push("<ul class=\"md-list\">"); inList = true; }
      out.push(`<li>${inline(bullet[1])}</li>`);
      continue;
    }
    if (inList) { out.push("</ul>"); inList = false; }
    const heading = line.match(/^(#{1,3})\s+(.*)$/);
    if (heading) {
      const level = Math.min(4, heading[1].length + 2);
      out.push(`<h${level} class="md-h">${inline(heading[2])}</h${level}>`);
    } else if (line.trim() === "") {
      out.push("<div class=\"md-gap\"></div>");
    } else {
      out.push(`<p class="md-p">${inline(line)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}
