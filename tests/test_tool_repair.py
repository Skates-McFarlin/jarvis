"""Deterministic repair of model-written tool proposals."""

import json
import unittest

from jarvis.tool_repair import heal_arguments, heal_envelope, normalize_json
from jarvis.tool_schema import ToolError, validate_arguments


class RepairTests(unittest.TestCase):
    def healed(self, raw, action, **arguments):
        envelope, repaired = heal_envelope(raw)
        self.assertTrue(repaired)
        self.assertEqual(envelope.action, action)
        self.assertEqual(envelope.arguments.model_dump(include=set(arguments)), arguments)

    def test_valid_proposals_are_not_touched(self):
        raw = '{"action":"draft_create","arguments":{"name":"a.md","content":"{x: \'y\',}"}}'
        envelope, repaired = heal_envelope(raw)
        self.assertFalse(repaired)
        self.assertEqual(envelope.arguments.content, "{x: 'y',}")

    def test_syntax_slips_heal(self):
        want = {"query": "from:alice", "limit": 5}
        for raw in (
            '```json\n{"action":"email_search","arguments":{"query":"from:alice","limit":5}}\n```',
            '{"action":"email_search","arguments":{"query":"from:alice","limit":5,},}',
            "{'action':'email_search','arguments':{'query':'from:alice','limit':5}}",
            '{action:"email_search",arguments:{query:"from:alice",limit:5}}',
            '{"action":"email_search","arguments":{"query":"from:alice","limit":5}}}',
        ):
            with self.subTest(raw=raw):
                self.healed(raw, "email_search", **want)

    def test_text_content_survives_repair(self):
        self.healed('{"action":"draft_create","arguments":{"name":"a.md","content":"One\n\tTwo, \\"three\\" it\\\'s"}}',
                    "draft_create", content='One\n\tTwo, "three" it\'s')
        self.healed('{"action":"file_read","arguments":{"path":"C:\\Docs\\Plan.md"}}', "file_read",
                    path="C:\\Docs\\Plan.md")
        self.healed("{'action':'draft_create','arguments':{'name':'a.md','content':'Say \"hi\", True, None,}'}}",
                    "draft_create", content='Say "hi", True, None,}')

    def test_type_slips_heal(self):
        self.healed('{"action":"Email_Search","arguments":{"query":null,"limit":"5"}}', "email_search",
                    query="", limit=5)
        self.healed('{"action":"email_search","arguments":"{\\"limit\\": 3.0}"}', "email_search", limit=3)
        self.healed('{"action":"email_draft_create","arguments":{"to":"a@example.com","cc":"","subject":"S",'
                    '"body":"B","format":"Text"}}', "email_draft_create", to=["a@example.com"], cc=[], format="text")
        self.healed('{"action":"none","arguments":null}', "none")
        self.healed('{"action":"email_read","arguments":"{}"}', "email_read", query="")
        plan, repaired = heal_arguments("workspace_plan", '{"summary":"s","python_source_check":"true",'
                                        '"creates":{"path":"a.py","content":""}}')
        self.assertTrue(repaired)
        self.assertTrue(plan.python_source_check)
        self.assertEqual(plan.creates[0].path, "a.py")

    def test_ambiguous_or_unsafe_proposals_still_fail(self):
        draft = '{"action":"draft_create","arguments":%s}'
        for raw, code in (
            (draft % '{"name":"a.md","name":"b.md","content":"x",}', "invalid_json"),
            (draft % '{"name":"a.md","content":"cut o', "invalid_json"),
            (draft % '{"name":"a.md","content":', "invalid_json"),
            (draft % '{"name":"a.md","content":"say "hi" now"}', "invalid_json"),
            (draft % '{"name":"a.md","content":123}', "invalid_arguments"),
            (draft % '{"name":"a.md","content":"x","extra":1}', "invalid_arguments"),
            ('{"action":"file_read","arguments":{"path":"C:\\Docs\\notes.md"}}', "invalid_json"),
            ('{"action":"email_search","arguments":{"limit":50}}', "invalid_arguments"),
            ('{"action":"email_search","arguments":{"limit":NaN}}', "invalid_json"),
            ('{"action":"none","arguments":{}}{"action":"email_read","arguments":{}}', "invalid_json"),
            ('{"action":"shell","arguments":{}}', "invalid_arguments"),
            ('I will not run {"action":"email_read","arguments":{}}', "invalid_json"),
            ("", "invalid_json"), ("[" * 70000, "invalid_json"),
        ):
            with self.subTest(raw=raw[:80]):
                with self.assertRaises(ToolError) as caught:
                    heal_envelope(raw)
                self.assertEqual(caught.exception.code, code)
        # A flat list of words could be one command or several, so it is not wrapped.
        with self.assertRaises(ToolError):
            heal_arguments("workspace_plan", '{"summary":"s","run_checks":["pytest","-q"]}')

    def test_unclosed_brackets_fail_instead_of_defaulting_the_rest(self):
        for name, raw in (
            ("workspace_plan", '{"summary":"s","deletes":["old.py"'),
            ("workspace_plan", '{"summary":"s","deletes":["old.py"]'),
            ("email_draft_create", '{"subject":"Update","body":"Hello"'),
            ("email_draft_create", '```json\n{"subject":"Update","body":"Hello"\n```'),
            ("email_search", '{"query":"from:alice","limit":1'),
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ToolError) as caught:
                    heal_arguments(name, raw)
                self.assertEqual(caught.exception.code, "invalid_json")
        for raw in ('{"action":"email_search","arguments":{"query":"from:alice"',
                    '{"action":"email_search","arguments":{"query":"from:alice"}',
                    '{"action":"email_search","arguments":"{\\"query\\":\\"from:alice\\""}'):
            with self.subTest(raw=raw):
                with self.assertRaises(ToolError):
                    heal_envelope(raw)

    def test_adjacent_numbers_are_not_joined(self):
        self.assertIsNone(normalize_json('{"limit": 1 0}'))

    def test_user_supplied_arguments_stay_strict(self):
        with self.assertRaises(ToolError):
            validate_arguments("email_search", '{"limit":"5",}')

    def test_repair_matches_json_for_valid_input(self):
        for value in ({"a": [1, -2.5e3, True, None, "x\\y\n\u2603"], "b": {}}, [], "text", 0):
            text = json.dumps(value)
            self.assertEqual(json.loads(normalize_json(text)), value)

    def test_single_leading_think_block_strips_safely(self):
        want = {"query": "from:alice", "limit": 5}
        for raw in (
            '<think>Let me check Alice\'s mail.</think>{"action":"email_search","arguments":{"query":"from:alice","limit":5}}',
            '<think>Line 1\n{"action":"none","arguments":{}}\n</think>\n{"action":"email_search","arguments":{"query":"from:alice","limit":5}}',
            '<THINK>Reasoning</THINK>\n```json\n{"action":"email_search","arguments":{"query":"from:alice","limit":5}}\n```',
            "<think>Reasoning</think> {'action':'email_search','arguments':{'query':'from:alice','limit':5,}}",
        ):
            with self.subTest(raw=raw[:80]):
                self.healed(raw, "email_search", **want)

        # <think> inside a JSON string value is untouched by strict parsing.
        literal = '{"action":"draft_create","arguments":{"name":"a.md","content":"<think>keep me</think>"}}'
        envelope, repaired = heal_envelope(literal)
        self.assertFalse(repaired)
        self.assertEqual(envelope.arguments.content, "<think>keep me</think>")

        # Unclosed, duplicated, prefixed, suffixed, empty, truncated, or ambiguous cases still fail.
        for bad in (
            '<think>unclosed reasoning {"action":"email_read","arguments":{}}',
            '<think>first</think><think>second</think>{"action":"email_read","arguments":{}}',
            'Sure! <think>reasoning</think>{"action":"email_read","arguments":{}}',
            '<think>reasoning</think> I will not run {"action":"email_read","arguments":{}}',
            '<think>{"action":"email_read","arguments":{}}</think>',
            '<think>reasoning</think>   ',
            '<think>reasoning</think>{"action":"email_search","arguments":{"query":"from:alice"',
            '<think>reasoning</think>{"action":"none","arguments":{}}{"action":"email_read","arguments":{}}',
            '<think>reasoning</think>{"action":"draft_create","arguments":{"name":"a.md","name":"b.md","content":"x"}}',
        ):
            with self.subTest(bad=bad[:80]):
                with self.assertRaises(ToolError) as caught:
                    heal_envelope(bad)
                self.assertEqual(caught.exception.code, "invalid_json")


if __name__ == "__main__":
    unittest.main()
