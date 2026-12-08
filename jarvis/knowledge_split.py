"""Split source code and HTML into passages that follow their structure.

Both splitters yield (heading, first line, last line, part, text) and keep original line numbers.
"""

import re
from html.parser import HTMLParser


# A line that introduces a named function, class or type in the languages Jarvis indexes.
DEFINITION = re.compile(r"""^(?P<indent>\s*)
    (?:(?:export|default|declare|public|private|protected|internal|static|final|abstract|sealed|partial|
          async|override|virtual|inline|extern|unsafe|open|data|suspend|pub(?:\([^)]*\))?)\s+)*
    (?:
        (?:def|class|function\*?|interface|enum|struct|trait|fn|fun|func|module|namespace|record|protocol|
           extension|object|mixin|type|impl(?:<[^>]*>)?|model)\s+(?:\([^)]*\)\s*)?(?P<name>[A-Za-z_$][\w$]*)
      | (?:const|let|var)\s+(?P<value>[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*
            (?:async\s+)?(?:function\b|class\b|\([^)]*\)\s*(?::[^=]+)?=>|\(\s*$|[\w$]+\s*=>)
      | (?i:create)\s+(?i:or\s+replace\s+)?(?i:table|view|function|procedure|trigger|index)\s+
            (?i:if\s+not\s+exists\s+)?(?P<sql>[\w."]+)
    )""", re.VERBOSE)
LEADING = re.compile(r"\s*(?:@|#(?!include)|//|/\*|\*|--)")  # Decorators and comments belong to what follows.


def code_passages(body, title, limit, first=1):
    """Break at definitions, then at blank lines, and name each passage after the code it belongs to."""
    lines = body.splitlines()
    names, scores = {}, {}
    for index, line in enumerate(lines):
        if match := DEFINITION.match(line):
            names[index] = match["name"] or match["value"] or match["sql"]
            start = index
            while start and LEADING.match(lines[start - 1]):
                start -= 1
            indent = len(match["indent"].expandtabs(4))
            scores[start] = max(scores.get(start, 0), 6 if indent == 0 else 4 if indent <= 4 else 3)
        elif index and line.strip() and not lines[index - 1].strip():
            scores.setdefault(index, 1 if line[0].isspace() else 2)

    part = 0

    def depth(index):
        line = lines[index].expandtabs(4)
        return len(line) - len(line.lstrip())

    def symbol(low, high):
        """Name a passage after the definition it opens or sits inside, else the first one it contains."""
        opening = next((index for index in range(low, high + 1) if not LEADING.match(lines[index])), low)
        if opening in names:
            return names[opening]
        # Walking back, only a definition shallower than every line since then can still be open.
        level, enclosing = depth(low), None
        for index in range(low - 1, -1, -1):
            if not level:
                break
            if lines[index].strip() and not lines[index].lstrip().startswith((")", "]", "}")):
                if depth(index) < level:
                    level = depth(index)
                    if index in names:
                        enclosing = index
                        break
        if enclosing is None:
            enclosing = next((index for index in range(low, high + 1) if index in names), None)
        return names.get(enclosing)

    def passage(rows):
        nonlocal part
        while rows and not rows[0][1].strip():
            rows = rows[1:]
        while rows and not rows[-1][1].strip():
            rows = rows[:-1]
        if not rows:
            return None
        low, high = rows[0][0], rows[-1][0]
        name = symbol(low, high)
        result = (f"{title} · {name}" if name else title, low + first, high + first, part,
                  "\n".join(text for _, text in rows))
        part += 1
        return result

    pending, length = [], 0
    for index, line in enumerate(lines):
        if scores.get(index) == 6 and length >= limit // 2:
            if found := passage(pending):
                yield found
            pending, length = [], 0
        for offset in range(0, max(1, len(line)), limit):
            piece = line[offset:offset + limit]
            while pending and length + len(piece) > limit:
                # Take the strongest break that still leaves a useful passage, preferring later ones.
                cut, best, size = len(pending), 0, 0
                for position, (row, text) in enumerate(pending):
                    if position and size >= limit // 4 and scores.get(row, 0) >= max(best, 1):
                        cut, best = position, scores[row]
                    size += len(text) + 1
                if scores.get(index, 0) >= max(best, 1) and not offset:
                    cut = len(pending)
                if found := passage(pending[:cut]):
                    yield found
                pending = pending[cut:]
                length = sum(len(text) + 1 for _, text in pending)
            if piece.strip() or pending:
                pending.append((index, piece))
                length += len(piece) + 1
    if found := passage(pending):
        yield found


class _Page(HTMLParser):
    BLOCKS = frozenset("""address article aside blockquote body br button caption dd details dialog div dl dt fieldset
        figcaption figure footer form h1 h2 h3 h4 h5 h6 header hr label li main nav ol option p pre section select
        summary table tbody td textarea tfoot th thead title tr ul video""".split())
    HIDDEN = frozenset({"style", "svg", "template", "noscript"})
    HEADINGS = frozenset({"title", "h1", "h2", "h3", "h4", "h5", "h6"})
    LABELS = ("alt", "aria-label", "placeholder")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []  # (is heading, first line, last line, text)
        self.scripts = []  # (first line, source)
        self.words, self.start, self.end = [], 0, 0
        self.heading = False
        self.hidden = None
        self.depth = 0
        self.script = None

    def flush(self):
        text = " ".join(" ".join(self.words).split())
        if text:
            self.blocks.append((self.heading, self.start, self.end, text))
        self.words = []

    def add(self, text, line):
        if text.strip():
            if not self.words:
                self.start = line + len(text[:len(text) - len(text.lstrip())].splitlines()[1:])
            self.words.append(text)
            self.end = line + text.rstrip().count("\n")

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            self.depth += tag == self.hidden
            return
        values = dict(attrs)
        if tag in self.HIDDEN:
            self.hidden, self.depth = tag, 1
        elif tag == "script":
            kind = (values.get("type") or "").lower()
            # Inline programs are worth searching. Embedded data blocks repeat the page.
            self.script = [] if "src" not in values and kind in {"", "module", "text/javascript"} else False
        else:
            if tag in self.BLOCKS:
                self.flush()
                self.heading = tag in self.HEADINGS
            for name in self.LABELS:
                if values.get(name):
                    self.add(values[name], self.getpos()[0])

    def handle_startendtag(self, tag, attrs):
        if tag not in self.HIDDEN and tag != "script":
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if self.hidden:
            self.depth -= tag == self.hidden
            if not self.depth:
                self.hidden = None
        elif tag == "script":
            if self.script:
                self.scripts.append((self.script[0][0], "".join(text for _, text in self.script)))
            self.script = None
        elif tag in self.BLOCKS:
            self.flush()
            self.heading = False

    def handle_data(self, data):
        line = self.getpos()[0]
        if self.script is not None:
            if self.script is not False:
                self.script.append((line, data))
        elif not self.hidden:
            self.add(data, line)


def html_passages(body, title, limit):
    """Index what a page says, under its headings, plus its inline scripts. Markup and styles are left out."""
    page = _Page()
    page.feed(body)
    page.close()
    page.flush()
    heading, part, pending, length = title, 0, [], 0

    def passage():
        return heading, pending[0][0], pending[-1][1], part, "\n".join(text for _, _, text in pending)

    found = False
    for is_heading, first, last, text in page.blocks:
        if is_heading:
            if pending:
                found = True
                yield passage()
            heading, part, pending, length = text[:160], 0, [(first, last, text)], len(text) + 1
            continue
        for offset in range(0, len(text), limit):
            piece = text[offset:offset + limit]
            if pending and length + len(piece) > limit:
                found = True
                yield passage()
                part, pending, length = part + 1, [], 0
            pending.append((first, last, piece))
            length += len(piece) + 1
    if pending:
        found = True
        yield passage()
    for line, source in page.scripts:
        for row in code_passages(source, title, limit, first=line):
            found = True
            yield row
    if not found:
        yield from code_passages(body, title, limit)
