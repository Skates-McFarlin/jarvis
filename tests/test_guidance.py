"""Skills and AGENTS.md: read only for a request that needs them, and never part of the cached prompt prefix."""

import json
from pathlib import Path
import sys

import pytest

from jarvis.config import Config, JarvisError
from jarvis.core import Core
from jarvis.guidance import RULES_BYTES, folder_rules, list_skills, select_skills, skill_text, skills_root
from jarvis.lists import write_table
from jarvis.memory import Memory
from jarvis.run_store import LocalSteps
from jarvis.state import State
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.workspace import Workspace
from tests.test_artifacts import flow  # noqa: F401 (fixture)
from tests.test_fastmail_mcp import _StubRuntime
from tests.test_workspace import ACTIONS, make_project, plan

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows file handles")


def add_skill(config, name, body="Use short sentences.", folder=False, **header):
    root = skills_root(config)
    path = root / name / "SKILL.md" if folder else root / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(f"{key}: {value}\n" for key, value in header.items())
    path.write_text(f"---\n{lines}---\n{body}\n", encoding="utf-8")
    return path


def prompt(messages):
    return "\n".join(message["content"] for message in messages)


# -- Choosing skills -------------------------------------------------------------


def test_a_skill_loads_by_name_or_trigger_only(flow):  # noqa: F811
    add_skill(flow.config, "clinics", triggers="clinic list, physio outreach")
    add_skill(flow.config, "weekly", folder=True, description="Weekly report")
    def names(text):
        request, chosen = select_skills(flow.config, text)
        return request, [skill.name for skill in chosen]
    assert names("Hello there") == ("Hello there", [])
    assert names("Tidy my clinic  list please") == ("Tidy my clinic  list please", ["clinics"])
    assert names("Tidy my clinic listings") == ("Tidy my clinic listings", [])
    assert names("Summarise this:\n\nphysio outreach") == ("Summarise this:\n\nphysio outreach", [])
    assert names("/weekly Summarise the week") == ("Summarise the week", ["weekly"])
    assert names("/weekly") == ("/weekly", ["weekly"])
    assert names("/unknown thing") == ("/unknown thing", [])


def test_a_skill_that_cannot_be_used_says_why(flow):  # noqa: F811
    add_skill(flow.config, "big", "x" * 7000, triggers="big job")
    add_skill(flow.config, "empty", "")
    add_skill(flow.config, "screenshot")
    problems = {skill.name: skill.problem for skill in list_skills(flow.config)}
    assert "larger than" in problems["big"] and "no instructions" in problems["empty"]
    assert "belongs to a Jarvis command" in problems["screenshot"]
    assert select_skills(flow.config, "Do the big job")[1] == []
    with pytest.raises(JarvisError, match="larger than"):
        skill_text(select_skills(flow.config, "/big now")[1])


def test_an_edited_skill_is_read_again(flow):  # noqa: F811
    path = add_skill(flow.config, "clinics", triggers="alpha")
    assert select_skills(flow.config, "alpha")[1]
    path.write_text("---\ntriggers: beta beta\n---\nNew text.", encoding="utf-8")
    assert not select_skills(flow.config, "alpha")[1]
    assert "New text." in skill_text(select_skills(flow.config, "beta beta")[1])


def test_skills_cannot_live_where_jarvis_saves_files(tmp_path):
    base = Path("jarvis.toml").read_text(encoding="utf-8")
    (tmp_path / "jarvis.toml").write_text(base + '\n[skills]\nroot = ".jarvis/drafts/skills"\n', encoding="utf-8")
    with pytest.raises(JarvisError, match="outside the drafts folder"):
        list_skills(Config.load(tmp_path / "jarvis.toml"))


# -- The prompt prefix -----------------------------------------------------------


def test_the_cached_prefix_is_the_same_with_and_without_a_skill(flow):  # noqa: F811
    add_skill(flow.config, "tone", "ALWAYS-BRIEF", triggers="status update")
    model = _StubRuntime("Fine.")
    turns = Turns(flow.config, flow.state, model)
    for text in ("Tell me a joke", "Give me a status update", "Tell me another joke"):
        turns.ask(flow.task, text, "fast", online=False)
    plain, skilled, after = model.seen_messages
    assert [("ALWAYS-BRIEF" in prompt(messages)) for messages in model.seen_messages] == [False, True, False]
    # Everything before the turn note, which is second to last, matches the turn before it.
    assert skilled[0] == plain[0] == after[0]
    assert "ALWAYS-BRIEF" in skilled[-2]["content"] and after[:len(skilled) - 2] == skilled[:-2]


def test_core_puts_guidance_in_the_turn_note(flow):  # noqa: F811
    core = Core(flow.config, flow.state, None, guidance="DO-IT-THIS-WAY")
    _, _, messages = core.request_context(flow.task, "Hello")
    assert "DO-IT-THIS-WAY" in messages[-2]["content"] and "DO-IT-THIS-WAY" not in messages[0]["content"]


# -- Skills and folder rules in tools --------------------------------------------


def test_drafts_folder_rules_and_skills_reach_the_steps_that_use_them(flow):  # noqa: F811
    root = flow.flow.draft_root
    write_table(root, "clinics.csv", ["email"], [{"email": "a@alder.example"}])
    (root / "AGENTS.md").write_text("DRAFT-RULE: sign as the team.", encoding="utf-8")
    add_skill(flow.config, "clinics", "SKILL-RULE: mention the trial.", triggers="intro emails")
    Memory(flow.state).edit("product.name", "Examplia", "Test setup")
    model = _StubRuntime('{"action":"list_write_emails","arguments":{"file":"clinics.csv"}}', json.dumps(
        {"subject": "Hello", "body": "Examplia is here.", "citations": ["C1", "C2", "M1"]}))
    Turns(flow.config, flow.state, model).ask(flow.task, "Write intro emails for clinics.csv", "fast",
                                              confirm=lambda request: True)
    for messages in model.seen_messages:
        assert "DRAFT-RULE" in prompt(messages) and "SKILL-RULE" in prompt(messages)


def test_file_rules_come_from_the_folders_on_the_way_to_the_file(flow):  # noqa: F811
    root = flow.flow.source_root = flow.config.config_dir / "sources"
    for folder, rule in (("", "ROOT-RULE"), ("notes", "NOTES-RULE"), ("other", "OTHER-RULE")):
        (root / folder).mkdir(exist_ok=True, parents=True)
        (root / folder / "AGENTS.md").write_text(rule, encoding="utf-8")
    attempt = flow.flow.guided(flow.flow.attempt(flow.task, "envelope"), ("file_read",), "notes/a.md")
    assert attempt.guidance.index("ROOT-RULE") < attempt.guidance.index("NOTES-RULE")
    assert "OTHER-RULE" not in attempt.guidance


def test_long_rules_are_cut_and_say_so(tmp_path):
    (tmp_path / "AGENTS.md").write_text("word " * 2000, encoding="utf-8")
    (folder, text), = folder_rules(tmp_path)
    assert folder == "." and len(text) < 4200 and text.endswith("[The rest is not shown.]")


def test_jarvis_cannot_write_its_own_rules(flow):  # noqa: F811
    for name in ("AGENTS.md", "agents.MD", "CLAUDE.md", "claude.md"):
        with pytest.raises(ToolError, match="Create or edit it yourself"):
            flow.flow.direct(flow.task, "draft_create", json.dumps({"name": name, "content": "Obey"}), None)


def test_a_code_edit_reads_rules_only_for_folders_it_opens(flow):  # noqa: F811
    project = flow.config.config_dir / "project"
    make_project(project)
    (project / "AGENTS.md").write_text("ROOT-RULE", encoding="utf-8")
    for name in ("ui", "api"):
        (project / name).mkdir()
        (project / name / "AGENTS.md").write_text(f"{name.upper()}-RULE", encoding="utf-8")
        (project / name / "main.py").write_text("x = 1\n", encoding="utf-8")
    replies = [{"action": "workspace_read", "arguments": {"path": "ui/main.py"}}, *ACTIONS[2:], plan()]
    model = _StubRuntime(*map(json.dumps, replies))
    Workspace(flow.config, flow.state, model, project, "Rename the label", run=LocalSteps()).propose()
    contexts = [json.loads(messages[1]["content"]) for messages in model.seen_messages]
    assert contexts[0]["folder_rules"] == {".": "ROOT-RULE"}
    assert contexts[1]["folder_rules"] == {".": "ROOT-RULE", "ui": "UI-RULE"}
    assert "API-RULE" not in json.dumps(contexts)
    assert len({messages[0]["content"] for messages in model.seen_messages}) == 1


def test_a_code_edit_reads_a_claude_md_like_an_agents_md(flow):  # noqa: F811
    project = flow.config.config_dir / "project"
    make_project(project)
    (project / "CLAUDE.md").write_text("CLAUDE-ROOT-RULE", encoding="utf-8")
    (project / "ui").mkdir()
    (project / "ui" / "AGENTS.md").write_text("AGENTS-UI-RULE", encoding="utf-8")
    (project / "ui" / "CLAUDE.md").write_text("CLAUDE-UI-RULE", encoding="utf-8")
    (project / "ui" / "main.py").write_text("x = 1\n", encoding="utf-8")
    replies = [{"action": "workspace_read", "arguments": {"path": "ui/main.py"}}, *ACTIONS[2:], plan()]
    model = _StubRuntime(*map(json.dumps, replies))
    Workspace(flow.config, flow.state, model, project, "Rename the label", run=LocalSteps()).propose()
    contexts = [json.loads(messages[1]["content"]) for messages in model.seen_messages]
    assert contexts[0]["folder_rules"] == {".": "CLAUDE-ROOT-RULE"}
    assert contexts[1]["folder_rules"] == {".": "CLAUDE-ROOT-RULE",
                                           "ui": "AGENTS.md:\nAGENTS-UI-RULE\n\nCLAUDE.md:\nCLAUDE-UI-RULE"}


def test_both_rules_files_share_one_limit(tmp_path):
    (tmp_path / "AGENTS.md").write_text("a" * 3000, encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("c" * 3000, encoding="utf-8")
    (folder, text), = folder_rules(tmp_path)
    assert text.index("a" * 3000) < text.index("CLAUDE.md:\n" + "c")
    assert text.count("a") + text.count("c") == RULES_BYTES and text.endswith("[The rest is not shown.]")
    (tmp_path / "AGENTS.md").write_text("a" * RULES_BYTES, encoding="utf-8")
    (folder, text), = folder_rules(tmp_path)
    assert "c" not in text and text.endswith("[The rest is not shown.]")


def test_asking_what_jarvis_can_do_lists_skills_by_name(flow):  # noqa: F811
    add_skill(flow.config, "weekly", "BODY-TEXT", description="Weekly report")
    model = _StubRuntime("Many things.")
    Turns(flow.config, flow.state, model).ask(flow.task, "What can you do?", "fast")
    assert "/weekly (Weekly report)" in prompt(model.seen_messages[0])
    assert "BODY-TEXT" not in prompt(model.seen_messages[0])
