"""Incremental streaming Markdown parser and theme-aware syntax highlighter.

Designed for low-latency Qt QTextDocument rendering without QWebEngineView:
- Parses Markdown into top-level blocks (headings, paragraphs, lists, tables,
  blockquotes, horizontal rules, and fenced code blocks).
- Commits completed blocks once so subsequent streamed tokens only update the
  single open tail block in O(delta) time.
- Highlights fenced code blocks line-by-line incrementally using compiled regex
  rules and theme-aware palettes (light, dark, high-contrast).
- Strictly HTML-escapes all user and model text before wrapping styled spans.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Literal, Sequence

from .tokens import LIGHT_THEME, ResolvedTheme, ThemeTokens


BlockKind = Literal[
    "heading",
    "paragraph",
    "list",
    "table",
    "blockquote",
    "code",
    "hr",
]


@dataclass(frozen=True, slots=True)
class SyntaxPalette:
    """Theme-aware syntax highlighting colors for fenced code blocks."""

    keyword: str
    string: str
    comment: str
    number: str
    builtin: str
    decorator: str
    operator: str
    tag: str
    diff_add: str
    diff_del: str


_SYNTAX_PALETTES: dict[ResolvedTheme, SyntaxPalette] = {
    ResolvedTheme.LIGHT: SyntaxPalette(
        keyword="#8F2D8C",
        string="#1F6F3D",
        comment="#6A737D",
        number="#0B57A4",
        builtin="#9A4E00",
        decorator="#7C4D00",
        operator="#4B5563",
        tag="#0F5F9A",
        diff_add="#156734",
        diff_del="#B42318",
    ),
    ResolvedTheme.DARK: SyntaxPalette(
        keyword="#D2A8FF",
        string="#A5D6A7",
        comment="#8B949E",
        number="#79C0FF",
        builtin="#FFA657",
        decorator="#E3B341",
        operator="#C9D1D9",
        tag="#7EE787",
        diff_add="#7CE38B",
        diff_del="#FF938B",
    ),
    ResolvedTheme.HIGH_CONTRAST: SyntaxPalette(
        keyword="#FFFF00",
        string="#7FFFD4",
        comment="#C8C8C8",
        number="#80D8FF",
        builtin="#FFD180",
        decorator="#FFEA00",
        operator="#FFFFFF",
        tag="#7FFFD4",
        diff_add="#76FF03",
        diff_del="#FF5252",
    ),
}


def syntax_palette_for(tokens: ThemeTokens) -> SyntaxPalette:
    return _SYNTAX_PALETTES.get(tokens.name, _SYNTAX_PALETTES[ResolvedTheme.LIGHT])


# ---------------------------------------------------------------------------
# Fast regex-based line syntax highlighter (zero external runtime deps)
# ---------------------------------------------------------------------------
_LANG_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "py3": "python",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
    "ps1": "powershell",
    "pwsh": "powershell",
    "yml": "yaml",
    "jsonc": "json",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "h": "c",
    "rs": "rust",
    "golang": "go",
    "cs": "csharp",
    "xml": "html",
    "svg": "html",
    "patch": "diff",
}

_PYTHON_KEYWORDS = (
    "False|None|True|and|as|assert|async|await|break|case|class|continue|def|del|"
    "elif|else|except|finally|for|from|global|if|import|in|is|lambda|match|"
    "nonlocal|not|or|pass|raise|return|try|while|with|yield"
)
_PYTHON_BUILTINS = (
    "abs|all|any|bool|bytes|callable|dict|dir|enumerate|eval|exec|filter|float|"
    "format|getattr|hasattr|hash|id|int|isinstance|issubclass|iter|len|list|map|"
    "max|min|next|object|open|ord|print|property|range|repr|reversed|round|set|"
    "setattr|slice|sorted|staticmethod|classmethod|str|sum|super|tuple|type|zip"
)
_JS_KEYWORDS = (
    "as|async|await|break|case|catch|class|const|continue|debugger|default|delete|"
    "do|else|enum|export|extends|false|finally|for|from|function|if|implements|"
    "import|in|instanceof|interface|let|new|null|of|package|private|protected|"
    "public|readonly|return|static|super|switch|this|throw|true|try|type|typeof|"
    "undefined|var|void|while|with|yield"
)
_JS_BUILTINS = (
    "Array|Boolean|Date|Error|JSON|Map|Math|Number|Object|Promise|RegExp|Set|"
    "String|Symbol|console|document|window|fetch|setTimeout|clearTimeout"
)
_CLAN_KEYWORDS = (
    "auto|bool|break|case|catch|char|class|const|constexpr|continue|default|defer|"
    "delete|do|double|else|enum|extern|false|final|float|fn|for|func|go|goto|if|"
    "impl|import|in|inline|int|interface|let|long|match|mod|mut|namespace|new|nil|"
    "null|nullptr|override|package|private|protected|pub|public|return|select|self|"
    "Self|short|signed|sizeof|static|struct|switch|template|this|throw|trait|true|"
    "try|type|typedef|typename|uint|unsigned|unsafe|use|using|var|virtual|void|"
    "volatile|where|while"
)
_SQL_KEYWORDS = (
    "ADD|ALL|ALTER|AND|AS|ASC|BETWEEN|BY|CASE|CAST|CREATE|DATABASE|DELETE|DESC|"
    "DISTINCT|DROP|ELSE|END|EXISTS|FALSE|FROM|FULL|GROUP|HAVING|IN|INDEX|INNER|"
    "INSERT|INTO|IS|JOIN|KEY|LEFT|LIKE|LIMIT|NOT|NULL|OFFSET|ON|OR|ORDER|OUTER|"
    "PRIMARY|RIGHT|SELECT|SET|TABLE|THEN|TRUE|UNION|UNIQUE|UPDATE|VALUES|VIEW|"
    "WHEN|WHERE|WITH"
)
_SHELL_KEYWORDS = (
    "if|then|else|elif|fi|for|in|do|done|while|until|case|esac|function|return|"
    "local|export|unset|readonly|shift|exit|break|continue|echo|printf|cd|pwd|"
    "test|true|false|param|foreach|try|catch|finally|throw"
)

_TOKEN_REGEXES: dict[str, re.Pattern[str]] = {
    "python": re.compile(
        r"(?P<comment>#[^\n]*)"
        r"|(?P<string>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
        r"|(?P<decorator>@[A-Za-z_][A-Za-z0-9_.]*)"
        r"|(?P<keyword>\b(?:" + _PYTHON_KEYWORDS + r")\b)"
        r"|(?P<builtin>\b(?:" + _PYTHON_BUILTINS + r")\b)"
        r"|(?P<number>\b0[xXoObB][0-9a-fA-F_]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    ),
    "javascript": re.compile(
        r"(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
        r"|(?P<string>`(?:\\.|[^`\\])*`|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
        r"|(?P<keyword>\b(?:" + _JS_KEYWORDS + r")\b)"
        r"|(?P<builtin>\b(?:" + _JS_BUILTINS + r")\b)"
        r"|(?P<number>\b0[xXoObB][0-9a-fA-F_]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    ),
    "typescript": re.compile(
        r"(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
        r"|(?P<string>`(?:\\.|[^`\\])*`|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
        r"|(?P<decorator>@[A-Za-z_][A-Za-z0-9_.]*)"
        r"|(?P<keyword>\b(?:" + _JS_KEYWORDS + r")\b)"
        r"|(?P<builtin>\b(?:" + _JS_BUILTINS + r"|string|number|boolean|unknown|never|any)\b)"
        r"|(?P<number>\b0[xXoObB][0-9a-fA-F_]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    ),
    "json": re.compile(
        r"(?P<tag>\"(?:\\.|[^\"\\])*\"\s*(?=:))"
        r"|(?P<string>\"(?:\\.|[^\"\\])*\")"
        r"|(?P<keyword>\b(?:true|false|null)\b)"
        r"|(?P<number>-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    ),
    "sql": re.compile(
        r"(?P<comment>--[^\n]*|/\*[\s\S]*?\*/)"
        r"|(?P<string>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")"
        r"|(?P<keyword>\b(?:" + _SQL_KEYWORDS + r")\b)"
        r"|(?P<number>\b\d+(?:\.\d+)?\b)",
        re.IGNORECASE,
    ),
    "shell": re.compile(
        r"(?P<comment>#[^\n]*)"
        r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'[^']*')"
        r"|(?P<builtin>\$\{?[A-Za-z_][A-Za-z0-9_]*\}?)"
        r"|(?P<keyword>\b(?:" + _SHELL_KEYWORDS + r")\b)"
        r"|(?P<number>\b\d+(?:\.\d+)?\b)"
    ),
    "powershell": re.compile(
        r"(?P<comment>#[^\n]*)"
        r"|(?P<string>\"(?:`.|[^\"`])*\"|'[^']*')"
        r"|(?P<builtin>\$[A-Za-z_][A-Za-z0-9_:]*)"
        r"|(?P<keyword>\b(?:" + _SHELL_KEYWORDS + r")\b)"
        r"|(?P<number>\b\d+(?:\.\d+)?\b)",
        re.IGNORECASE,
    ),
    "yaml": re.compile(
        r"(?P<comment>#[^\n]*)"
        r"|(?P<tag>^[ \t]*[A-Za-z0-9_.-]+(?=\s*:))"
        r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'[^']*')"
        r"|(?P<keyword>\b(?:true|false|null|yes|no|on|off)\b)"
        r"|(?P<number>-?\b\d+(?:\.\d+)?\b)"
    ),
    "toml": re.compile(
        r"(?P<comment>#[^\n]*)"
        r"|(?P<decorator>^\s*\[[^\]]+\])"
        r"|(?P<tag>^[ \t]*[A-Za-z0-9_.-]+(?=\s*=))"
        r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'[^']*')"
        r"|(?P<keyword>\b(?:true|false)\b)"
        r"|(?P<number>-?\b\d+(?:\.\d+)?\b)"
    ),
    "html": re.compile(
        r"(?P<comment><!--[\s\S]*?-->)"
        r"|(?P<string>\"[^\"]*\"|'[^']*')"
        r"|(?P<tag></?[A-Za-z][A-Za-z0-9:-]*|/?>)"
    ),
    "css": re.compile(
        r"(?P<comment>/\*[\s\S]*?\*/)"
        r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
        r"|(?P<tag>[A-Za-z-]+(?=\s*:))"
        r"|(?P<decorator>[.#][A-Za-z_-][A-Za-z0-9_-]*)"
        r"|(?P<number>\b\d+(?:\.\d+)?(?:px|pt|em|rem|%|vh|vw|s|ms)?\b|#[0-9a-fA-F]{3,8}\b)"
    ),
    "clike": re.compile(
        r"(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
        r"|(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
        r"|(?P<decorator>#[A-Za-z_][A-Za-z0-9_]*)"
        r"|(?P<keyword>\b(?:" + _CLAN_KEYWORDS + r")\b)"
        r"|(?P<number>\b0[xXoObB][0-9a-fA-F_]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)"
    ),
}


def normalize_language(language: str) -> str:
    lang = (language or "").strip().lower()
    if not lang:
        return ""
    lang = lang.split()[0]
    return _LANG_ALIASES.get(lang, lang)


def _pattern_for_language(language: str) -> re.Pattern[str] | None:
    norm = normalize_language(language)
    if norm in _TOKEN_REGEXES:
        return _TOKEN_REGEXES[norm]
    if norm in {"c", "cpp", "rust", "go", "java", "csharp", "kotlin", "swift"}:
        return _TOKEN_REGEXES["clike"]
    if norm == "diff":
        return None
    if norm:
        return _TOKEN_REGEXES["clike"]
    return None


def highlight_code_line(line: str, language: str, tokens: ThemeTokens) -> str:
    """Return HTML-escaped, syntax-highlighted markup for a single line of code."""
    palette = syntax_palette_for(tokens)
    norm = normalize_language(language)

    if norm == "diff":
        escaped = html.escape(line, quote=False)
        if line.startswith("+") and not line.startswith("+++"):
            return f'<span style="color:{palette.diff_add};">{escaped}</span>'
        if line.startswith("-") and not line.startswith("---"):
            return f'<span style="color:{palette.diff_del};">{escaped}</span>'
        if line.startswith("@@"):
            return f'<span style="color:{palette.decorator};font-weight:600;">{escaped}</span>'
        return escaped

    pattern = _pattern_for_language(norm)
    if pattern is None or not line:
        return html.escape(line, quote=False)

    parts: list[str] = []
    pos = 0
    color_map = {
        "keyword": palette.keyword,
        "string": palette.string,
        "comment": palette.comment,
        "number": palette.number,
        "builtin": palette.builtin,
        "decorator": palette.decorator,
        "operator": palette.operator,
        "tag": palette.tag,
    }
    for match in pattern.finditer(line):
        start, end = match.span()
        if start > pos:
            parts.append(html.escape(line[pos:start], quote=False))
        kind = match.lastgroup
        token_text = html.escape(match.group(0), quote=False)
        color = color_map.get(kind or "")
        if color:
            if kind == "keyword":
                parts.append(f'<span style="color:{color};font-weight:600;">{token_text}</span>')
            elif kind == "comment":
                parts.append(f'<span style="color:{color};font-style:italic;">{token_text}</span>')
            else:
                parts.append(f'<span style="color:{color};">{token_text}</span>')
        else:
            parts.append(token_text)
        pos = end
    if pos < len(line):
        parts.append(html.escape(line[pos:], quote=False))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Inline Markdown renderer (bold, italic, inline code, strikethrough, links)
# ---------------------------------------------------------------------------
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_BOLD_ITALIC_RE = re.compile(r"\*\*\*([^\n*]+?)\*\*\*")
_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^\n*]+?)\*(?!\*)|(?<!\w)_([^\n_]+?)_(?!\w)")
_STRIKE_RE = re.compile(r"~~([^\n~]+?)~~")


def _safe_href(url: str) -> str | None:
    stripped = url.strip()
    lower = stripped.lower()
    if lower.startswith(("http://", "https://", "mailto:")):
        return html.escape(stripped, quote=True)
    return None


def _mono_family_css(tokens: ThemeTokens) -> str:
    return ", ".join(f"'{f}'" for f in tokens.typography.mono_fallbacks) + ", monospace"


def _sans_family_css(tokens: ThemeTokens) -> str:
    return ", ".join(f"'{f}'" for f in tokens.typography.sans_fallbacks) + ", sans-serif"


def render_inline_markdown(text: str, tokens: ThemeTokens) -> str:
    """Render inline Markdown formatting into safe Qt rich-text HTML."""
    if not text:
        return ""
    c = tokens.colors
    mono_css = _mono_family_css(tokens)

    # Extract inline code spans first so formatting inside backticks is untouched.
    code_placeholders: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_placeholders)
        code_html = (
            f'<code style="font-family:{mono_css};'
            f'background-color:{c.bg_code};color:{c.text_primary};'
            f'padding:1px 4px;">{html.escape(m.group(1), quote=False)}</code>'
        )
        code_placeholders.append(code_html)
        return f"\x00CODE{idx}\x00"

    working = _INLINE_CODE_RE.sub(_stash_code, text)
    working = html.escape(working, quote=False)

    # Links: [label](url)
    def _replace_link(m: re.Match[str]) -> str:
        label = m.group(1)
        href = _safe_href(html.unescape(m.group(2)))
        if href is None:
            return label
        return f'<a href="{href}" style="color:{c.accent};text-decoration:underline;">{label}</a>'

    working = _LINK_RE.sub(_replace_link, working)
    working = _BOLD_ITALIC_RE.sub(r"<b><i>\1</i></b>", working)
    working = _BOLD_RE.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", working)
    working = _ITALIC_RE.sub(lambda m: f"<i>{m.group(1) or m.group(2)}</i>", working)
    working = _STRIKE_RE.sub(r"<s>\1</s>", working)

    # Restore inline code placeholders.
    for idx, snippet in enumerate(code_placeholders):
        working = working.replace(f"\x00CODE{idx}\x00", snippet)
    return working


# ---------------------------------------------------------------------------
# Block structures & HTML rendering
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MarkdownBlock:
    """A single parsed top-level Markdown block ready for Qt QTextDocument layout."""

    kind: BlockKind
    raw_text: str
    html_body: str
    language: str = ""
    code_text: str = ""
    level: int = 0
    closed: bool = True


_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})[ \t]*([^\n`~]*)$")
_HEADING_RE = re.compile(r"^[ ]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*$")
_HR_RE = re.compile(r"^[ ]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_UL_RE = re.compile(r"^([ ]{0,6})([-*+])[ \t]+(.*)$")
_OL_RE = re.compile(r"^([ ]{0,6})(\d+)\.[ \t]+(.*)$")
_BQ_RE = re.compile(r"^[ ]{0,3}>[ ]?(.*)$")
_TABLE_SEP_RE = re.compile(r"^[ ]{0,3}\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-{3,}:?[ \t]*\|?[ \t]*$")


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_header_pair(first_line: str, second_line: str) -> bool:
    if "|" not in first_line:
        return False
    return bool(_TABLE_SEP_RE.match(second_line))


def _render_heading(level: int, text: str, tokens: ThemeTokens) -> str:
    t = tokens.typography
    c = tokens.colors
    sizes = {
        1: t.display_pt,
        2: t.title_pt,
        3: t.section_pt,
        4: t.prose_pt,
        5: t.body_pt,
        6: t.caption_pt,
    }
    pt = sizes.get(level, t.section_pt)
    rendered = render_inline_markdown(text, tokens)
    return (
        f'<div style="font-size:{pt:g}pt;font-weight:600;color:{c.text_primary};'
        f'margin:4px 0 4px 0;">{rendered}</div>'
    )


def _render_paragraph(lines: Sequence[str], tokens: ThemeTokens) -> str:
    c = tokens.colors
    rendered_lines = [render_inline_markdown(line, tokens) for line in lines]
    body = "<br/>".join(rendered_lines)
    return f'<div style="color:{c.text_primary};margin:2px 0;">{body}</div>'


def _render_blockquote(lines: Sequence[str], tokens: ThemeTokens) -> str:
    c = tokens.colors
    stripped = []
    for line in lines:
        m = _BQ_RE.match(line)
        stripped.append(m.group(1) if m else line)
    inner = "<br/>".join(render_inline_markdown(l, tokens) for l in stripped)
    return (
        f'<table width="100%" cellspacing="0" cellpadding="0" style="margin:3px 0;">'
        f'<tr>'
        f'<td width="3" style="background-color:{c.accent_border};"></td>'
        f'<td style="padding:4px 10px;background-color:{c.bg_subtle};color:{c.text_secondary};">'
        f'{inner}</td></tr></table>'
    )


def _render_list(lines: Sequence[str], tokens: ThemeTokens) -> str:
    c = tokens.colors
    first_is_ordered = bool(_OL_RE.match(lines[0])) if lines else False
    tag = "ol" if first_is_ordered else "ul"
    items: list[str] = []
    for line in lines:
        m_ul = _UL_RE.match(line)
        m_ol = _OL_RE.match(line)
        if m_ul:
            items.append(render_inline_markdown(m_ul.group(3), tokens))
        elif m_ol:
            items.append(render_inline_markdown(m_ol.group(3), tokens))
        elif items:
            items[-1] += "<br/>" + render_inline_markdown(line.strip(), tokens)
        else:
            items.append(render_inline_markdown(line.strip(), tokens))
    li_html = "".join(f'<li style="margin:2px 0;color:{c.text_primary};">{item}</li>' for item in items)
    return f'<{tag} style="margin:3px 0 3px 18px;padding:0;">{li_html}</{tag}>'


def _render_table(lines: Sequence[str], tokens: ThemeTokens) -> str:
    c = tokens.colors
    if len(lines) < 2:
        return _render_paragraph(lines, tokens)
    headers = _split_table_row(lines[0])
    body_rows = [_split_table_row(row) for row in lines[2:] if row.strip()]

    border = f"1px solid {c.border_default}"
    th_cells = "".join(
        f'<th style="text-align:left;padding:5px 8px;border:{border};'
        f'background-color:{c.bg_subtle};color:{c.text_primary};font-weight:600;">'
        f'{render_inline_markdown(cell, tokens)}</th>'
        for cell in headers
    )
    tr_html = [f"<tr>{th_cells}</tr>"]
    for row in body_rows:
        padded = row + [""] * max(0, len(headers) - len(row))
        td_cells = "".join(
            f'<td style="padding:4px 8px;border:{border};color:{c.text_primary};">'
            f'{render_inline_markdown(cell, tokens)}</td>'
            for cell in padded[: len(headers)]
        )
        tr_html.append(f"<tr>{td_cells}</tr>")
    return (
        f'<table cellspacing="0" cellpadding="0" '
        f'style="border-collapse:collapse;margin:4px 0;border:{border};">'
        f'{"".join(tr_html)}</table>'
    )


def _render_hr(tokens: ThemeTokens) -> str:
    c = tokens.colors
    return f'<hr style="border:none;border-top:1px solid {c.divider};margin:6px 0;"/>'


def _render_code_html(highlighted_lines: Sequence[str], tokens: ThemeTokens) -> str:
    mono_css = _mono_family_css(tokens)
    c = tokens.colors
    t = tokens.typography
    joined = "\n".join(highlighted_lines)
    return (
        f'<pre style="margin:0;white-space:pre-wrap;font-family:{mono_css};'
        f'font-size:{t.mono_pt:g}pt;color:{c.text_primary};">{joined}</pre>'
    )


def wrap_block_document_html(block_html: str, tokens: ThemeTokens) -> str:
    """Wrap a rendered block fragment with theme font defaults for QTextDocument."""
    sans_css = _sans_family_css(tokens)
    c = tokens.colors
    t = tokens.typography
    return (
        f'<html><body style="margin:0;padding:0;font-family:{sans_css};'
        f'font-size:{t.prose_pt:g}pt;color:{c.text_primary};">{block_html}</body></html>'
    )


# ---------------------------------------------------------------------------
# Incremental Streaming Markdown Parser
# ---------------------------------------------------------------------------
class IncrementalMarkdownParser:
    """Block-incremental Markdown parser for live streaming assistant turns.

    - Completed blocks are committed to ``committed_blocks`` once and never re-parsed.
    - ``append(delta)`` only parses newly arrived lines and updates ``tail_block``.
    - Open fenced code blocks highlight completed lines incrementally so even long
      streaming code blocks stay O(delta) per token batch.
    """

    def __init__(self, tokens: ThemeTokens | None = None) -> None:
        self._tokens: ThemeTokens = tokens or LIGHT_THEME
        self._committed: list[MarkdownBlock] = []
        self._tail_block: MarkdownBlock | None = None

        # Incremental line accumulator for the active (not yet terminated by \n) line
        self._line_buf: str = ""

        # Active non-code block state
        self._open_kind: BlockKind | None = None
        self._open_lines: list[str] = []

        # Active fenced code block state
        self._in_fence: bool = False
        self._fence_char: str = "`"
        self._fence_len: int = 3
        self._fence_lang: str = ""
        self._fence_raw_lines: list[str] = []
        self._fence_highlighted_lines: list[str] = []

        # Telemetry for verifying incremental behavior in tests
        self.tail_rebuilds: int = 0
        self.committed_builds: int = 0

    @property
    def tokens(self) -> ThemeTokens:
        return self._tokens

    @property
    def committed_blocks(self) -> tuple[MarkdownBlock, ...]:
        return tuple(self._committed)

    @property
    def tail_block(self) -> MarkdownBlock | None:
        return self._tail_block

    def all_blocks(self) -> list[MarkdownBlock]:
        if self._tail_block is not None:
            return [*self._committed, self._tail_block]
        return list(self._committed)

    def code_blocks(self) -> list[tuple[int, MarkdownBlock]]:
        return [
            (idx, block)
            for idx, block in enumerate(self.all_blocks())
            if block.kind == "code"
        ]

    def reset(self, tokens: ThemeTokens | None = None) -> None:
        if tokens is not None:
            self._tokens = tokens
        self._committed.clear()
        self._tail_block = None
        self._line_buf = ""
        self._open_kind = None
        self._open_lines.clear()
        self._in_fence = False
        self._fence_char = "`"
        self._fence_len = 3
        self._fence_lang = ""
        self._fence_raw_lines.clear()
        self._fence_highlighted_lines.clear()
        self.tail_rebuilds = 0
        self.committed_builds = 0

    def append(self, delta: str) -> tuple[int, bool]:
        """Feed a streamed text delta.

        Returns ``(newly_committed_count, tail_changed)``.
        """
        if not delta:
            return 0, False

        before_committed = len(self._committed)
        # Normalize CRLF cleanly without scanning previous content
        normalized = delta.replace("\r\n", "\n").replace("\r", "\n")
        self._line_buf += normalized

        if "\n" in self._line_buf:
            parts = self._line_buf.split("\n")
            completed_lines = parts[:-1]
            self._line_buf = parts[-1]
            for line in completed_lines:
                self._process_completed_line(line)

        self._rebuild_tail()
        newly_committed = len(self._committed) - before_committed
        return newly_committed, True

    def finalize(self) -> list[MarkdownBlock]:
        """Flush any partial line and commit the open tail block."""
        if self._line_buf:
            partial = self._line_buf
            self._line_buf = ""
            self._process_completed_line(partial)

        if self._in_fence:
            self._commit_fence(closed=True)
        elif self._open_lines:
            self._commit_open_block()

        self._tail_block = None
        return list(self._committed)

    # ------------------------------------------------------------------
    # Internal block state machine
    # ------------------------------------------------------------------
    def _process_completed_line(self, line: str) -> None:
        if self._in_fence:
            stripped = line.strip()
            if (
                len(stripped) >= self._fence_len
                and set(stripped) == {self._fence_char}
            ):
                self._commit_fence(closed=True)
                return
            self._fence_raw_lines.append(line)
            self._fence_highlighted_lines.append(
                highlight_code_line(line, self._fence_lang, self._tokens)
            )
            return

        # Blank line closes any open non-code block
        if not line.strip():
            if self._open_lines:
                self._commit_open_block()
            return

        # Opening code fence
        m_fence = _FENCE_OPEN_RE.match(line)
        if m_fence:
            if self._open_lines:
                self._commit_open_block()
            fence_str, lang = m_fence.group(1), m_fence.group(2).strip()
            self._in_fence = True
            self._fence_char = fence_str[0]
            self._fence_len = len(fence_str)
            self._fence_lang = lang
            self._fence_raw_lines = []
            self._fence_highlighted_lines = []
            return

        # Single-line heading
        m_head = _HEADING_RE.match(line)
        if m_head:
            if self._open_lines:
                self._commit_open_block()
            level = len(m_head.group(1))
            text = m_head.group(2)
            self._committed.append(
                MarkdownBlock(
                    kind="heading",
                    raw_text=line,
                    html_body=_render_heading(level, text, self._tokens),
                    level=level,
                    closed=True,
                )
            )
            self.committed_builds += 1
            return

        # Horizontal rule (only when not directly inside a table)
        if _HR_RE.match(line) and self._open_kind != "table":
            if self._open_lines:
                self._commit_open_block()
            self._committed.append(
                MarkdownBlock(
                    kind="hr",
                    raw_text=line,
                    html_body=_render_hr(self._tokens),
                    closed=True,
                )
            )
            self.committed_builds += 1
            return

        # Blockquote line
        if _BQ_RE.match(line):
            if self._open_lines and self._open_kind != "blockquote":
                self._commit_open_block()
            self._open_kind = "blockquote"
            self._open_lines.append(line)
            return

        # List item line
        if _UL_RE.match(line) or _OL_RE.match(line):
            if self._open_lines and self._open_kind != "list":
                self._commit_open_block()
            self._open_kind = "list"
            self._open_lines.append(line)
            return

        # Table transition: previous single paragraph line + table separator line
        if (
            self._open_kind == "paragraph"
            and len(self._open_lines) == 1
            and _is_table_header_pair(self._open_lines[0], line)
        ):
            self._open_kind = "table"
            self._open_lines.append(line)
            return

        if self._open_kind == "table":
            if "|" in line:
                self._open_lines.append(line)
                return
            self._commit_open_block()

        if self._open_kind in {"blockquote", "list"}:
            # Continuation of list or blockquote if indented, otherwise new paragraph
            if line.startswith(("  ", "\t")):
                self._open_lines.append(line)
                return
            self._commit_open_block()

        self._open_kind = "paragraph"
        self._open_lines.append(line)

    def _commit_fence(self, *, closed: bool) -> None:
        code_text = "\n".join(self._fence_raw_lines)
        html_body = _render_code_html(self._fence_highlighted_lines, self._tokens)
        fence_delim = self._fence_char * self._fence_len
        raw = f"{fence_delim}{self._fence_lang}\n{code_text}\n{fence_delim}"
        self._committed.append(
            MarkdownBlock(
                kind="code",
                raw_text=raw,
                html_body=html_body,
                language=self._fence_lang,
                code_text=code_text,
                closed=closed,
            )
        )
        self.committed_builds += 1
        self._in_fence = False
        self._fence_lang = ""
        self._fence_raw_lines = []
        self._fence_highlighted_lines = []

    def _commit_open_block(self) -> None:
        if not self._open_lines:
            self._open_kind = None
            return
        block = self._build_non_code_block(
            self._open_kind or "paragraph",
            self._open_lines,
            closed=True,
        )
        self._committed.append(block)
        self.committed_builds += 1
        self._open_lines = []
        self._open_kind = None

    def _build_non_code_block(
        self,
        kind: BlockKind,
        lines: Sequence[str],
        *,
        closed: bool,
    ) -> MarkdownBlock:
        raw = "\n".join(lines)
        if kind == "blockquote":
            body = _render_blockquote(lines, self._tokens)
        elif kind == "list":
            body = _render_list(lines, self._tokens)
        elif kind == "table":
            body = _render_table(lines, self._tokens)
        else:
            body = _render_paragraph(lines, self._tokens)
        return MarkdownBlock(kind=kind, raw_text=raw, html_body=body, closed=closed)

    def _rebuild_tail(self) -> None:
        self.tail_rebuilds += 1
        if self._in_fence:
            if self._line_buf:
                hl_lines = [
                    *self._fence_highlighted_lines,
                    highlight_code_line(self._line_buf, self._fence_lang, self._tokens),
                ]
                raw_lines = [*self._fence_raw_lines, self._line_buf]
            else:
                hl_lines = self._fence_highlighted_lines
                raw_lines = self._fence_raw_lines
            code_text = "\n".join(raw_lines)
            self._tail_block = MarkdownBlock(
                kind="code",
                raw_text=code_text,
                html_body=_render_code_html(hl_lines, self._tokens),
                language=self._fence_lang,
                code_text=code_text,
                closed=False,
            )
            return

        lines = list(self._open_lines)
        kind = self._open_kind
        if self._line_buf:
            # Handle partial single-line heading live while streaming
            if not lines:
                m_head = _HEADING_RE.match(self._line_buf)
                if m_head:
                    level = len(m_head.group(1))
                    self._tail_block = MarkdownBlock(
                        kind="heading",
                        raw_text=self._line_buf,
                        html_body=_render_heading(level, m_head.group(2), self._tokens),
                        level=level,
                        closed=False,
                    )
                    return
                if _BQ_RE.match(self._line_buf):
                    kind = "blockquote"
                elif _UL_RE.match(self._line_buf) or _OL_RE.match(self._line_buf):
                    kind = "list"
                else:
                    kind = "paragraph"
            lines.append(self._line_buf)

        if not lines:
            self._tail_block = None
            return

        self._tail_block = self._build_non_code_block(kind or "paragraph", lines, closed=False)


def parse_markdown(text: str, tokens: ThemeTokens | None = None) -> list[MarkdownBlock]:
    """Parse a complete Markdown string into rendered blocks."""
    parser = IncrementalMarkdownParser(tokens=tokens)
    if text:
        parser.append(text)
    return parser.finalize()
