/**
 * Read-only page extractor injected on demand by Jarvis.
 * Supports modern Reddit (shreddit), old.reddit.com, Readability-style articles, and active selection.
 * Never mutates the page DOM or triggers clicks/forms.
 */
(() => {
  const url = window.location.href;
  const host = window.location.hostname.toLowerCase();
  const title = (document.title || host).trim();
  const ogImage = document.querySelector('meta[property="og:image"]')?.content || "";
  const safeThumb = /^https?:\/\//i.test(ogImage) ? ogImage : "";
  const selection = (window.getSelection?.()?.toString() || "").trim();

  const cleanText = (value) =>
    String(value || "")
      .replace(/\r/g, "")
      .replace(/[ \t]+\n/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();

  const extractReddit = () => {
    const subMatch = window.location.pathname.match(/\/r\/([^/]+)/i);
    const subreddit = subMatch ? `r/${subMatch[1]}` : "Reddit";
    const lines = [];

    // Modern Reddit (shreddit web components)
    const shPost = document.querySelector("shreddit-post");
    if (shPost) {
      const postTitle = shPost.getAttribute("post-title") || document.querySelector("h1")?.innerText || title;
      const author = shPost.getAttribute("author") || "";
      const score = shPost.getAttribute("score") || "";
      lines.push(`# ${cleanText(postTitle)}`);
      lines.push(`*${subreddit}${author ? ` · u/${author}` : ""}${score ? ` · ${score} pts` : ""}*`);
      const bodyEl =
        shPost.querySelector('[slot="text-body"]') ||
        document.querySelector('[data-post-click-location="text-body"]');
      if (bodyEl?.innerText) {
        lines.push("", cleanText(bodyEl.innerText).slice(0, 6000));
      }
      const comments = Array.from(document.querySelectorAll("shreddit-comment")).slice(0, 28);
      if (comments.length) {
        lines.push("", "## Top Comments");
        for (const c of comments) {
          const cAuthor = c.getAttribute("author") || "user";
          const cScore = c.getAttribute("score") || "";
          const depth = Math.min(3, Number(c.getAttribute("depth") || 0));
          const cBody = c.querySelector('[slot="comment"]')?.innerText || "";
          const trimmed = cleanText(cBody);
          if (!trimmed || trimmed.length < 4) continue;
          const indent = "  ".repeat(depth);
          const prefix = depth > 0 ? `${indent}↳ ` : "- ";
          lines.push(`${prefix}**u/${cAuthor}**${cScore ? ` (${cScore})` : ""}: ${trimmed.slice(0, 900)}`);
        }
      }
      return {
        kind: "reddit",
        subtitle: subreddit,
        title: cleanText(postTitle) || title,
        text: lines.join("\n").slice(0, 26000),
      };
    }

    // old.reddit.com fallback
    const oldPost = document.querySelector(".thing.link");
    const oldTitle = document.querySelector("a.title")?.innerText || title;
    lines.push(`# ${cleanText(oldTitle)}`, `*${subreddit}*`);
    const selfText = document.querySelector(".expando .usertext-body")?.innerText || "";
    if (selfText) lines.push("", cleanText(selfText).slice(0, 6000));
    const oldComments = Array.from(document.querySelectorAll(".commentarea .comment .entry")).slice(0, 28);
    if (oldComments.length) {
      lines.push("", "## Top Comments");
      for (const entry of oldComments) {
        const cAuthor = entry.querySelector("a.author")?.innerText || "user";
        const cScore = entry.querySelector(".score.unvoted")?.innerText || "";
        const cBody = entry.querySelector(".usertext-body")?.innerText || "";
        const trimmed = cleanText(cBody);
        if (trimmed) {
          lines.push(`- **u/${cAuthor}**${cScore ? ` (${cScore})` : ""}: ${trimmed.slice(0, 900)}`);
        }
      }
    }
    return {
      kind: "reddit",
      subtitle: subreddit,
      title: cleanText(oldTitle) || title,
      text: lines.join("\n").slice(0, 26000),
    };
  };

  const extractArticle = () => {
    const root =
      document.querySelector("article") ||
      document.querySelector("main") ||
      document.querySelector('[role="main"]') ||
      document.body;
    const clone = root.cloneNode(true);
    const junk = clone.querySelectorAll(
      "script, style, noscript, nav, footer, aside, iframe, svg, form, [role='navigation'], [role='banner'], [aria-hidden='true']"
    );
    junk.forEach((el) => el.remove());
    const text = cleanText(clone.innerText || clone.textContent || "").slice(0, 26000);
    return {
      kind: "article",
      subtitle: host,
      title,
      text,
    };
  };

  const isReddit = host === "reddit.com" || host.endsWith(".reddit.com");
  const base = isReddit ? extractReddit() : extractArticle();

  return {
    url,
    domain: host,
    title: base.title,
    subtitle: base.subtitle,
    kind: selection ? "selection" : base.kind,
    text: base.text,
    selection: selection.slice(0, 12000),
    thumbnail_url: safeThumb,
  };
})();
