/**
 * Read-only page & DOM diagnostic inspector for Jarvis Chrome Dev Bridge.
 * Captures viewport/layout health, DOM structure, console/runtime errors, and failed network resources.
 */
(() => {
  const MAX_ERRORS = 40;
  const MAX_DOM_NODES = 80;
  const MAX_TEXT_CHARS = 8000;

  if (!window.__jarvisDevState) {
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
  }

  window.__jarvisRunDevInspect = (selector = "") => {
    const state = window.__jarvisDevState;
    const cleanSelector = typeof selector === "string" ? selector.trim().slice(0, 240) : "";

    // Collect failed network resources reported by PerformanceResourceTiming (Chromium responseStatus >= 400).
    const perfFailed = [];
    try {
      const entries = performance.getEntriesByType("resource") || [];
      for (const entry of entries) {
        if (typeof entry.responseStatus === "number" && entry.responseStatus >= 400) {
          perfFailed.push({
            url: String(entry.name || "").slice(0, 240),
            status: entry.responseStatus,
            initiator: String(entry.initiatorType || ""),
          });
          if (perfFailed.length >= 25) break;
        }
      }
    } catch {
      // Ignore if performance timing is restricted
    }

    const brokenImages = [];
    for (const img of Array.from(document.images || []).slice(0, 100)) {
      if (img.complete && img.naturalWidth === 0) {
        brokenImages.push({
          src: String(img.currentSrc || img.src || "").slice(0, 200),
          alt: String(img.alt || "").slice(0, 80),
        });
        if (brokenImages.length >= 10) break;
      }
    }

    const summarizeElement = (el) => {
      const rect = el.getBoundingClientRect();
      const style = window.getComputedStyle(el);
      return {
        tag: el.tagName.toLowerCase(),
        id: el.id || undefined,
        classes: typeof el.className === "string" ? el.className.trim().slice(0, 120) || undefined : undefined,
        role: el.getAttribute("role") || undefined,
        text: (el.innerText || el.getAttribute("aria-label") || el.getAttribute("placeholder") || "")
          .replace(/\s+/g, " ")
          .trim()
          .slice(0, 140) || undefined,
        rect: {
          x: Math.round(rect.x),
          y: Math.round(rect.y),
          w: Math.round(rect.width),
          h: Math.round(rect.height),
        },
        visible: style.display !== "none" && style.visibility !== "hidden" && rect.width > 0 && rect.height > 0,
      };
    };

    let root = document.body || document.documentElement;
    let selectorMatches = null;
    if (cleanSelector) {
      try {
        const matched = Array.from(document.querySelectorAll(cleanSelector));
        selectorMatches = {
          selector: cleanSelector,
          count: matched.length,
          elements: matched.slice(0, 15).map((el) => {
            const summary = summarizeElement(el);
            const cs = window.getComputedStyle(el);
            return {
              ...summary,
              styles: {
                display: cs.display,
                position: cs.position,
                color: cs.color,
                backgroundColor: cs.backgroundColor,
                fontSize: cs.fontSize,
                overflow: cs.overflow,
              },
            };
          }),
        };
        if (matched[0]) root = matched[0];
      } catch (err) {
        selectorMatches = { selector: cleanSelector, error: String(err.message || err) };
      }
    }

    const interactive = [];
    const nodes = root
      ? root.querySelectorAll("h1, h2, h3, nav, main, form, button, a[href], input, select, textarea, [role='alert'], [role='dialog']")
      : [];
    for (const el of Array.from(nodes).slice(0, MAX_DOM_NODES)) {
      interactive.push(summarizeElement(el));
    }

    const textExcerpt = String((root && root.innerText) || "")
      .replace(/[ \t]+\n/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim()
      .slice(0, MAX_TEXT_CHARS);

    const docEl = document.documentElement;
    return {
      url: location.href,
      title: document.title || "",
      ready_state: document.readyState,
      viewport: {
        width: window.innerWidth,
        height: window.innerHeight,
        scroll_width: docEl ? docEl.scrollWidth : window.innerWidth,
        scroll_height: docEl ? docEl.scrollHeight : window.innerHeight,
        horizontal_overflow: Boolean(docEl && docEl.scrollWidth > window.innerWidth + 2),
      },
      console_errors: state.consoleErrors.slice(-20),
      console_warnings: state.consoleWarnings.slice(-15),
      page_errors: state.pageErrors.slice(-20),
      failed_requests: perfFailed,
      broken_images: brokenImages,
      selector_matches: selectorMatches,
      dom_summary: interactive,
      text_excerpt: textExcerpt,
    };
  };

  const labelOf = (el) =>
    (el.innerText || el.getAttribute("aria-label") || el.value || el.getAttribute("title") ||
      el.querySelector?.("img[alt]")?.alt || el.getAttribute("placeholder") || el.name || "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 160);
  // A click on an icon or a text span reaches the button or link around it.
  const pressed = (el) => el.closest("button, a[href], input, [role='button'], label") || el;

  window.__jarvisDevDescribe = (selector) => {
    const el = document.querySelector(String(selector || "").trim() || "body");
    if (!el) return null;
    const target = pressed(el);
    const editable = "value" in target && !["button", "submit", "reset", "image"].includes(target.type);
    return {
      // Never the text in a field, which can be a password.
      label: editable
        ? (target.getAttribute("aria-label") || target.getAttribute("placeholder") || target.name || "").slice(0, 160)
        : labelOf(target),
      tag: target.tagName.toLowerCase(),
      type: String(target.type || ""),
    };
  };

  window.__jarvisDevClick = (selector, approvedLabel = null) => {
    const sel = String(selector || "").trim();
    if (!sel) throw new Error("Provide a CSS selector to click.");
    const el = document.querySelector(sel);
    if (!el) throw new Error(`No element matched selector: ${sel}`);
    if (approvedLabel !== null && window.__jarvisDevDescribe(sel)?.label !== approvedLabel) {
      throw new Error("The element changed after it was approved. Nothing was clicked.");
    }
    el.scrollIntoView({ block: "center", inline: "center" });
    el.click();
    return {
      clicked: true,
      selector: sel,
      tag: el.tagName.toLowerCase(),
      text: (el.innerText || el.getAttribute("aria-label") || "").trim().slice(0, 120),
      url: location.href,
    };
  };

  window.__jarvisDevType = (selector, text, clear = true) => {
    const sel = String(selector || "").trim();
    if (!sel) throw new Error("Provide a CSS selector to type into.");
    const el = document.querySelector(sel);
    if (!el) throw new Error(`No element matched selector: ${sel}`);
    el.scrollIntoView({ block: "center", inline: "center" });
    el.focus();
    const val = String(text ?? "");
    if ("value" in el) {
      const nextVal = clear ? val : `${el.value}${val}`;
      const proto = Object.getPrototypeOf(el);
      const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
      if (setter) setter.call(el, nextVal);
      else el.value = nextVal;
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
    } else if (el.isContentEditable) {
      el.textContent = clear ? val : `${el.textContent || ""}${val}`;
      el.dispatchEvent(new Event("input", { bubbles: true }));
    } else {
      throw new Error(`Matched element <${el.tagName.toLowerCase()}> is not editable.`);
    }
    return { typed: true, selector: sel, tag: el.tagName.toLowerCase(), length: val.length };
  };
})();
