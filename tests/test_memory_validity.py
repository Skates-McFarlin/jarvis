"""When a saved fact was true: valid_from dates, derived ends, forgetting, backdating and "as of" queries."""

import sqlite3
from pathlib import Path

import pytest

from jarvis.config import JarvisError
from jarvis.memory import Memory, ensure_assertion_columns, parse_when
from jarvis.state import State


@pytest.fixture
def setup(tmp_path: Path):
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    return state, Memory(state)


def resolve(state, memory, **options):
    with state.transaction("BEGIN") as db:
        return memory.resolve(db, **options)


def rows(state):
    with state.transaction("BEGIN") as db:
        return [dict(row) for row in db.execute("SELECT id,key,value,valid_from FROM memory_assertions ORDER BY id")]


def test_a_contradicting_fact_ends_the_old_one_and_keeps_its_history(setup):
    state, memory = setup
    first = memory.edit("user.city", "Leeds", "user edit", valid_from="2025-01-01")
    second = memory.edit("user.city", "York", "user edit", valid_from="2025-06-01")
    before = rows(state)

    current = resolve(state, memory, history=True)["user.city"]
    assert current["status"] == "active" and current["sources"][0]["value"] == "York"
    old, new = current["history"]
    assert (old["value"], old["valid_from"], old["valid_until"]) == ("Leeds", "2025-01-01 00:00:00", "2025-06-01 00:00:00")
    assert (new["value"], new["valid_until"]) == ("York", None)
    assert [first["revision"], second["revision"]] == [row["id"] for row in before]
    # The old row was not edited, and the end date is derived rather than stored.
    assert rows(state) == before
    with state.transaction("BEGIN") as db:
        assert "valid_to" not in {row[1] for row in db.execute("PRAGMA table_info(memory_assertions)")}
        assert memory.prompt_records(db)["user.city"]["value"] == "York"


def test_as_of_picks_the_fact_true_on_that_date(setup):
    state, memory = setup
    memory.edit("user.city", "Leeds", "user edit", valid_from="2025-01-01")
    memory.edit("user.city", "York", "user edit", valid_from="2025-06-01 10:30")

    def city(when):
        found = resolve(state, memory, as_of=parse_when(when, end_of_day=True))
        return found["user.city"]["sources"][0]["value"] if "user.city" in found else None

    assert city("2024-12-31") is None  # Nothing was known to be true yet.
    assert city("2025-03-15") == "Leeds"
    assert city("2025-06-01") == "York"  # A bare date includes facts dated during that day.
    assert city("2025-05-31") == "Leeds"


def test_forget_is_a_valueless_dated_row_and_a_later_fact_starts_again(setup):
    state, memory = setup
    memory.edit("user.city", "Leeds", "user edit", valid_from="2025-01-01")
    memory.edit("user.city", None, "user forgot", valid_from="2025-05-01")
    assert resolve(state, memory)["user.city"]["status"] == "forgotten"
    with state.transaction("BEGIN") as db:
        assert memory.prompt_records(db) == {}
    past = resolve(state, memory, as_of=parse_when("2025-04-30", end_of_day=True))["user.city"]
    assert (past["status"], past["sources"][0]["value"]) == ("active", "Leeds")
    assert [row["value"] for row in rows(state)] == ["Leeds", None]

    memory.edit("user.city", "York", "user edit")
    history = resolve(state, memory, history=True)["user.city"]
    assert history["status"] == "active" and history["sources"][0]["value"] == "York"
    assert [row["value"] for row in history["history"]] == ["Leeds", None, "York"]
    assert history["history"][0]["valid_until"] == "2025-05-01 00:00:00"


def test_a_backdated_fact_takes_its_place_in_the_timeline(setup):
    state, memory = setup
    memory.edit("user.city", "Leeds", "user edit", valid_from="2025-01-01")
    # "I moved to York in March", said later, ends Leeds in March and is true now.
    memory.edit("user.city", "York", "user edit", valid_from="2025-03-01")
    assert resolve(state, memory)["user.city"]["sources"][0]["value"] == "York"
    feb = resolve(state, memory, as_of=parse_when("2025-02-15", end_of_day=True))
    assert feb["user.city"]["sources"][0]["value"] == "Leeds"

    # A fact backdated to before the newest row fills the gap without replacing what is true now.
    memory.edit("user.job", "Engineer", "user edit", valid_from="2025-09-01")
    memory.edit("user.job", "Student", "user edit", valid_from="2025-02-01")
    assert resolve(state, memory)["user.job"]["sources"][0]["value"] == "Engineer"
    spring = resolve(state, memory, as_of=parse_when("2025-04-01", end_of_day=True))
    assert spring["user.job"]["sources"][0]["value"] == "Student"
    ordered = resolve(state, memory, history=True)["user.job"]["history"]
    assert [(row["value"], row["valid_until"]) for row in ordered] == [
        ("Student", "2025-09-01 00:00:00"), ("Engineer", None)]

    # A backdated forget ends the fact on that date.
    memory.edit("user.city", None, "user edit", valid_from="2025-08-01")
    assert resolve(state, memory)["user.city"]["status"] == "forgotten"
    july = resolve(state, memory, as_of=parse_when("2025-07-31", end_of_day=True))
    assert july["user.city"]["sources"][0]["value"] == "York"


def test_dates_in_the_future_or_unreadable_are_refused_and_the_named_entity_is_kept(setup):
    state, memory = setup
    with pytest.raises(JarvisError, match="future"):
        memory.edit("user.city", "Leeds", "user edit", valid_from="2999-01-01")
    with pytest.raises(JarvisError, match="YYYY-MM-DD"):
        memory.edit("user.city", "Leeds", "user edit", valid_from="last March")
    saved = memory.edit("partner.city", "Hull", "user edit", entity="Sam")
    assert saved["entity"] == "Sam" and isinstance(saved["entity_id"], int)
    source = resolve(state, memory)["partner.city"]["sources"][0]
    assert (source["entity_id"], source["entity"]) == (saved["entity_id"], "Sam")
    assert rows(state)[0]["key"] == "partner.city"


def test_a_later_sprint_job_ends_an_earlier_conflict_and_explicit_facts_still_win(setup):
    state, memory = setup

    def sprint(*values):
        for value in values:
            task = state.create("admin", "Sprint")
            state.update(task, {"memory": {"product.name": value}})
            state.complete(task)
        for _ in range(3 - len(values)):
            state.complete(state.create("admin", "Sprint"))
        memory.run()

    sprint("Apollo", "Zeus")
    assert resolve(state, memory)["product.name"]["status"] == "conflict"
    sprint("Hermes")
    current = resolve(state, memory, history=True)["product.name"]
    assert current["status"] == "active" and [row["value"] for row in current["sources"]] == ["Hermes"]
    assert len(current["history"]) == 3

    memory.edit("product.name", "Examplia", "founder correction")
    sprint("Oldbrand")
    assert resolve(state, memory)["product.name"]["sources"][0]["value"] == "Examplia"


def test_an_older_database_gets_the_columns_dated_from_when_each_fact_was_saved():
    db = sqlite3.connect(":memory:")
    db.execute("""CREATE TABLE memory_assertions (id INTEGER PRIMARY KEY, project TEXT, key TEXT, value TEXT,
                  authority TEXT, task_id INTEGER, generation INTEGER, source TEXT, created_at TEXT)""")
    db.executemany("INSERT INTO memory_assertions(project,key,value,authority,task_id,generation,source,created_at) "
                   "VALUES('p','product.name',?,?,?,1,'s',?)",
                   [("Apollo", "objective", 1, "2025-01-01 10:00:00"), ("Zeus", "objective", 2, "2025-01-01 10:00:01"),
                    ("Examplia", "explicit", None, "2025-02-01 09:00:00")])
    ensure_assertion_columns(db)
    ensure_assertion_columns(db)  # Running it again on every start changes nothing.
    assert db.execute("SELECT valid_from FROM memory_assertions ORDER BY id").fetchall() == [
        ("2025-01-01 10:00:01",), ("2025-01-01 10:00:01",), ("2025-02-01 09:00:00",)]
