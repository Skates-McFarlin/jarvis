/**
 * Lightweight document_start error collector injected ONLY on http://localhost/* and http://127.0.0.1/*.
 * Captures console.error, console.warn, uncaught errors, and unhandled rejections from initial page load
 * so Jarvis Dev Bridge sees boot-time errors before the first inspect_browser_tab call.
 */
(() => {
  if (window.__jarvisDevState) return;
  const MAX_ERRORS = 40;
  const state = {
    consoleErrors: [],
    consoleWarnings: [],
    pageErrors: [],
    failedRequests: [],
  };
  const pushBounded = (arr, item) => {
    arr.push(item);
    if (arr.length > MAX_ERRORS) arr.shift();
  };
  const formatArgs = (args) =>
    Array.from(args)
      .map((a) => {
        if (typeof a === "string") return a;
        if (a instanceof Error) return a.stack || a.message;
        try {
          return JSON.stringify(a);
        } catch {
          return String(a);
        }
      })
      .join(" ")
      .slice(0, 500);

  const origError = console.error;
  console.error = function (...args) {
    pushBounded(state.consoleErrors, { ts: Date.now(), message: formatArgs(args) });
    return origError.apply(this, args);
  };
  const origWarn = console.warn;
  console.warn = function (...args) {
    pushBounded(state.consoleWarnings, { ts: Date.now(), message: formatArgs(args) });
    return origWarn.apply(this, args);
  };
  window.addEventListener("error", (ev) => {
    pushBounded(state.pageErrors, {
      ts: Date.now(),
      message: String(ev.message || "Script error").slice(0, 500),
      source: String(ev.filename || "").slice(0, 200),
      line: Number(ev.lineno || 0),
      col: Number(ev.colno || 0),
    });
  });
  window.addEventListener("unhandledrejection", (ev) => {
    const reason = ev.reason instanceof Error ? ev.reason.stack || ev.reason.message : String(ev.reason || "");
    pushBounded(state.pageErrors, {
      ts: Date.now(),
      message: `UnhandledRejection: ${reason}`.slice(0, 500),
    });
  });
  window.__jarvisDevState = state;
})();
