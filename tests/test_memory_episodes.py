"""Episodes: every saved fact and suggestion points to the chat turn, email, file or edit it came from."""

import json
import sqlite3
from pathlib import Path

import pytest

from jarvis.config import JarvisError
from jarvis.memory import Memory, capture, capture_turn, content_hash, new_prompt_session
from jarvis.qml_bridge.workspace_vm import explanation_view
from jarvis.state import State


USER = "Remember that our project is called Quillmoor."


@pytest.fixture
def setup(tmp_path: Path):
    new_prompt_session()
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    return state, Memory(state)


def chat_turn(state, text=USER):
    with state.transaction("BEGIN IMMEDIATE") as db:
        task_id = db.execute("INSERT INTO tasks(project,role,goal) VALUES(?,'admin','Chat')",
                             (state.project,)).lastrowid
        turn_id = db.execute("INSERT INTO turns(task_id,generation,user_text,final_text) VALUES(?,1,?,'Noted.')",
                             (task_id, text)).lastrowid
        return task_id, turn_id, capture_turn(db, turn_id)


def test_the_table_has_the_agreed_columns_and_old_source_text_is_gone(setup):
    state, _ = setup
    with state.transaction("BEGIN") as db:
        def columns(table):
            return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
        assert columns("episodes") == ["id", "kind", "ref", "content_hash", "captured_at"]
        assert "source" not in columns("memory_assertions") and "episode_id" in columns("memory_assertions")
        assert "provenance" not in columns("memory_suggestions") and "episode_id" in columns("memory_suggestions")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO episodes(kind,ref,content_hash) VALUES('web','x','y')")


def test_an_accepted_suggestion_opens_the_exact_chat_turn(setup):
    state, memory = setup
    task_id, turn_id, episode = chat_turn(state)
    staged = memory.propose_fact("project.name", "The project is called Quillmoor.", episode,
                                 quote="our project is called Quillmoor", task_id=task_id)
    memory.accept(staged["id"])
    why = memory.explain("project.name")
    source = why["sources"][0]
    assert why["status"] == "active" and source["episode_id"] == episode
    assert (source["kind"], source["ref"], source["task_id"], source["text"], source["quote"], source["check"]) == (
        "turn", str(turn_id), task_id, USER, "our project is called Quillmoor", "unchanged")
    view = explanation_view(why)
    assert view["taskId"] == task_id and f"You said: “{USER}”" in view["text"]

    # The same turn is one episode, however many facts come from it.
    with state.transaction("BEGIN IMMEDIATE") as db:
        assert capture_turn(db, turn_id) == episode
        db.execute("UPDATE turns SET user_text='Something else' WHERE id=?", (turn_id,))
    assert memory.explain("project.name")["sources"][0]["check"] == "changed"
    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("DELETE FROM turns WHERE id=?", (turn_id,))
    gone = memory.explain("project.name")
    assert gone["sources"][0]["check"] == "missing"
    assert "no longer exists" in explanation_view(gone)["text"]


def test_a_replaced_key_points_to_the_same_turn(setup):
    state, memory = setup
    memory.edit("project.name", "Quillmoor", "Memory panel")
    _, _, episode = chat_turn(state, "Remember that the project title is Brackenfold now.")
    staged = memory.propose_fact("project.title", "Brackenfold", episode, replaces="project.name")
    memory.accept(staged["id"])
    assert memory.explain("project.name")["status"] == "forgotten"
    assert memory.explain("project.name")["sources"][0]["episode_id"] == episode


def test_an_edit_and_a_sprint_fact_are_the_users_own(setup):
    state, memory = setup
    memory.edit("product.name", "Examplia", "Founder confirmed current name")
    source = memory.explain("product.name")["sources"][0]
    assert (source["kind"], source["note"], source["check"]) == ("edit", "Founder confirmed current name", "unchanged")
    view = explanation_view(memory.explain("product.name"))
    assert "You saved it yourself (Founder confirmed current name)" in view["text"]
    with state.transaction("BEGIN") as db:
        assert memory.prompt_records(db)["product.name"]["source"] == "your edit (Founder confirmed current name)"

    task_id = state.create("admin", "Ship it")
    state.update(task_id, {"memory": {"outreach.max_words": "120", "outreach.tone": "Plain"}})
    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("UPDATE tasks SET status='completed',completed_generation=1 WHERE id=?", (task_id,))
        db.execute("INSERT INTO sprint_memory_jobs(project,generation) VALUES(?,1)", (state.project,))
    memory.run()
    words, tone = memory.explain("outreach.max_words")["sources"][0], memory.explain("outreach.tone")["sources"][0]
    assert words["episode_id"] == tone["episode_id"] and (words["kind"], words["task_id"], words["check"]) == (
        "edit", task_id, "unchanged")


def test_file_and_email_episodes(setup, tmp_path):
    state, memory = setup
    note = tmp_path / "brief.txt"
    note.write_text("The launch is in March.", encoding="utf-8")
    with state.transaction("BEGIN IMMEDIATE") as db:
        file_episode = capture(db, "file", str(note), note.read_bytes())
        mail_episode = capture(db, "email", "M123", "From the founder: the launch is in March.")
        assert db.execute("SELECT content_hash FROM episodes WHERE id=?", (file_episode,)).fetchone()[0] == \
            content_hash(b"The launch is in March.")
        for key, episode in (("launch.month", file_episode), ("launch.owner", mail_episode)):
            memory._insert(db, key, "March", episode)
    source = memory.explain("launch.month")["sources"][0]
    assert (source["path"], source["check"]) == (str(note), "unchanged")
    assert explanation_view(memory.explain("launch.month"))["path"] == str(note)
    note.write_text("The launch is in April.", encoding="utf-8")
    assert memory.explain("launch.month")["sources"][0]["check"] == "changed"
    note.unlink()
    assert memory.explain("launch.month")["sources"][0]["check"] == "missing"
    assert explanation_view(memory.explain("launch.month"))["path"] == ""
    mail = memory.explain("launch.owner")["sources"][0]
    assert (mail["message_id"], mail["check"], mail["label"]) == ("M123", "not_checked", "email M123")


def test_a_suggestion_needs_an_episode_and_explain_needs_a_fact(setup):
    _, memory = setup
    with pytest.raises(JarvisError):
        memory.propose_fact("project.name", "Quillmoor", 999)
    with pytest.raises(JarvisError):
        memory.explain("project.name")
    with pytest.raises(JarvisError):
        with memory.state.transaction("BEGIN IMMEDIATE") as db:
            capture(db, "web", "https://example.com", "page")


OLD_TABLES = """
DROP TABLE memory_assertions; DROP TABLE memory_suggestions; DROP TABLE episodes;
CREATE TABLE memory_assertions (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), key TEXT NOT NULL,
    value TEXT, authority TEXT NOT NULL CHECK(authority IN ('objective','explicit')),
    task_id INTEGER REFERENCES tasks(id), generation INTEGER NOT NULL,
    source TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    valid_from TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, entity_id TEXT,
    UNIQUE(project,key,task_id),
    CHECK((authority='objective' AND task_id IS NOT NULL AND value IS NOT NULL)
        OR (authority='explicit' AND task_id IS NULL))
);
CREATE TABLE memory_suggestions (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL REFERENCES projects(name), key TEXT NOT NULL,
    value TEXT NOT NULL, quote TEXT NOT NULL, replaces_key TEXT, replaces_value TEXT,
    status TEXT NOT NULL DEFAULT 'pending', task_id INTEGER, provenance TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, decided_at TEXT, prompt_session TEXT,
    assertion_ids TEXT NOT NULL DEFAULT '[]', conflicts TEXT NOT NULL DEFAULT '[]'
);
"""


def test_a_database_from_before_episodes_moves_its_sources_to_episodes(tmp_path):
    path = tmp_path / "old.sqlite3"
    state = State(path, "proj")
    task_id, turn_id, _ = chat_turn(state)
    sprint_task = state.create("admin", "Ship it")
    state.update(sprint_task, {"memory": {"outreach.tone": "Plain"}})
    db = sqlite3.connect(path)
    db.executescript(OLD_TABLES)
    db.executemany("INSERT INTO memory_suggestions(id,project,key,value,quote,status,task_id,provenance,created_at) "
                   "VALUES(?,'proj',?,?,?,?,?,?,'2026-12-11 09:30:00')", [
                       (1, "project.name", "Quillmoor", "project is called Quillmoor", "accepted", task_id,
                        f"chat {task_id}, 2026-12-11 09:30"),
                       (2, "user.city", "Leeds", "I live in Leeds", "pending", 99, "chat 99, 2026-12-11 09:31")])
    db.executemany("INSERT INTO memory_assertions(project,key,value,authority,task_id,generation,source,created_at) "
                   "VALUES('proj',?,?,?,?,1,?,'2026-12-11 10:00:00')", [
                       ("project.name", "Quillmoor", "explicit", None, f"accepted suggestion 1: chat {task_id}, x"),
                       ("product.name", "Examplia", "explicit", None, "Founder confirmed current name"),
                       ("outreach.tone", "Plain", "objective", sprint_task, f"task {sprint_task} / state.memory.x")])
    db.commit()
    db.close()

    state = State(path, "proj")
    State(path, "proj")  # Running it again on every start changes nothing.
    memory = Memory(state)
    accepted = memory.explain("project.name")["sources"][0]
    assert (accepted["kind"], accepted["ref"], accepted["text"], accepted["check"]) == (
        "turn", str(turn_id), USER, "unchanged")
    edit = memory.explain("product.name")["sources"][0]
    assert (edit["kind"], edit["note"], edit["captured_at"]) == (
        "edit", "Founder confirmed current name", "2026-12-11 10:00:00")
    sprint = memory.explain("outreach.tone")["sources"][0]
    assert (sprint["kind"], sprint["task_id"], sprint["check"]) == ("edit", sprint_task, "unchanged")
    # A suggestion whose chat is gone keeps its old note as the label.
    assert memory.pending()[0]["source"] == "chat 99, 2026-12-11 09:31"
    with state.transaction("BEGIN") as db:
        assert db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 4
        assert json.loads(json.dumps(memory.prompt_records(db)))["product.name"]["value"] == "Examplia"
