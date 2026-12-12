"""Markdown parsing and syntax highlighting for chat replies."""

import unittest

from jarvis.ui.markdown_stream import IncrementalMarkdownParser, parse_markdown
from jarvis.ui.tokens import DARK_THEME, HIGH_CONTRAST_THEME, LIGHT_THEME


class StreamingMarkdownAndHighlightingTests(unittest.TestCase):
    """Verify streamed Markdown structures, syntax highlighting, escaping, and incremental parsing."""

    def test_markdown_blocks_and_syntax_highlighting(self) -> None:
        sample = (
            "# Release Summary\n\n"
            "Here is **bold**, *italic*, `inline_code()`, and a [link](https://example.com).\n\n"
            "> Important note about <script>alert(1)</script> safety.\n\n"
            "- First item\n"
            "- Second item\n\n"
            "| Metric | Target |\n"
            "| --- | --- |\n"
            "| Typing p50 | <1 ms |\n"
            "| Scroll | 5,000+ rows |\n\n"
            "```python\n"
            "def greet(name: str) -> str:\n"
            "    # say hello\n"
            "    return f'Hello, {name}'\n"
            "```\n"
        )
        for tokens in (LIGHT_THEME, DARK_THEME, HIGH_CONTRAST_THEME):
            blocks = parse_markdown(sample, tokens)
            kinds = [b.kind for b in blocks]
            self.assertEqual(kinds, ["heading", "paragraph", "blockquote", "list", "table", "code"])
            self.assertEqual(blocks[0].level, 1)
            self.assertIn("<b>bold</b>", blocks[1].html_body)
            self.assertIn("<i>italic</i>", blocks[1].html_body)
            self.assertIn("inline_code()", blocks[1].html_body)
            self.assertIn("https://example.com", blocks[1].html_body)
            # Raw HTML must be escaped
            self.assertNotIn("<script>", blocks[2].html_body)
            self.assertIn("&lt;script&gt;", blocks[2].html_body)
            # Table rendered with headers & cells
            self.assertIn("<th", blocks[4].html_body)
            self.assertIn("Typing p50", blocks[4].html_body)
            # Fenced code block preserves raw code_text without fences and applies syntax spans
            code_block = blocks[5]
            self.assertEqual(code_block.language, "python")
            self.assertEqual(
                code_block.code_text,
                "def greet(name: str) -> str:\n    # say hello\n    return f'Hello, {name}'",
            )
            self.assertIn("<span style=", code_block.html_body)

    def test_incremental_parser_commits_blocks_once_without_reparsing(self) -> None:
        parser = IncrementalMarkdownParser(LIGHT_THEME)
        parser.append("# Heading\n\n")
        self.assertEqual(len(parser.committed_blocks), 1)
        self.assertEqual(parser.committed_builds, 1)

        parser.append("First paragraph ")
        parser.append("with more text.\n\n")
        self.assertEqual(len(parser.committed_blocks), 2)
        self.assertEqual(parser.committed_builds, 2)
        first_committed_obj = parser.committed_blocks[0]
        second_committed_obj = parser.committed_blocks[1]

        # Stream a fenced code block token-by-token
        for token in ["```python\n", "x = ", "42\n", "print(x)\n", "```\n"]:
            parser.append(token)
        self.assertEqual(len(parser.committed_blocks), 3)
        self.assertEqual(parser.committed_builds, 3)
        # Earlier committed blocks are identical object instances (never rebuilt)
        self.assertIs(parser.committed_blocks[0], first_committed_obj)
        self.assertIs(parser.committed_blocks[1], second_committed_obj)
        self.assertEqual(parser.committed_blocks[2].code_text, "x = 42\nprint(x)")


if __name__ == "__main__":
    unittest.main()
