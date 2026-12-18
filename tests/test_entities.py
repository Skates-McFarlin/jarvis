"""Entities: who or what each fact is about, found by exact alias, with merges only suggested by similarity."""

import json
import sqlite3
from pathlib import Path

import pytest

from jarvis.config import JarvisError
from jarvis.entities import Entities, alias_key, lookup
from jarvis.ledger import Ledger
from jarvis.memory import Memory
from jarvis.qml_bridge.workspace_vm import merge_view
from jarvis.state import State


class FakeEmbedder:
    """Unit vectors: names in the same group point the same way, any other name gets an axis of its own."""

    GROUPS = {"jon smith": 0, "john smith": 0, "jsmith@birch.example": 0, "birchwood": 1, "birch.example": 1,
              "birchwood labs": 1}

    dimensions = 64

    def __init__(self, available=True, model_name="fake-names"):
        self.available, self.calls, self.axes, self.model_name = available, [], {}, model_name

    def embed_batch(self, texts):
        self.calls.append(list(texts))
        if not self.available:
            return []
        vectors = []
        for text in texts:
            axis = self.GROUPS.get(text) if text in self.GROUPS else self.axes.setdefault(text, 2 + len(self.axes))
            vectors.append([1.0 if index == axis else 0.0 for index in range(self.dimensions)])
        return vectors


def batch(organizations=(), contacts=()):
    return json.dumps({"organizations": [dict(zip(("domain", "name", "source"), row)) for row in organizations],
                       "contacts": [dict(zip(("email", "domain", "name", "role", "source"), row)) for row in contacts]})


@pytest.fixture
def setup(tmp_path: Path):
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    return state, Memory(state)


def entity(state, entity_id):
    with state.transaction("BEGIN") as db:
        return dict(db.execute("SELECT * FROM entities WHERE id=?", (entity_id,)).fetchone())


def subject(state, memory, key):
    with state.transaction("BEGIN") as db:
        source = memory.resolve(db)[key]["sources"][-1]
    return source["entity_id"], source["entity"]


def test_a_project_starts_with_you_and_its_projects(tmp_path):
    State(tmp_path / "jarvis.sqlite3", "other")
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    listed = {(row["kind"], row["name"]): row["aliases"] for row in Entities(state).list()}
    assert listed == {("user", "You"): ["me", "user", "you"], ("project", "other"): ["other"],
                      ("project", "proj"): ["proj", "project"]}
    State(tmp_path / "jarvis.sqlite3", "proj")  # Starting again adds nothing.
    assert len(Entities(state).list()) == 3


def test_the_first_part_of_a_key_is_the_subject(setup):
    state, memory = setup
    you = memory.edit("user.name", "Sam", "user edit")
    assert you["entity"] == "You" and entity(state, you["entity_id"])["kind"] == "user"
    assert memory.edit("me.city", "Leeds", "user edit")["entity_id"] == you["entity_id"]
    assert memory.edit("project.deadline", "March", "user edit")["entity"] == "proj"
    assert subject(state, memory, "user.name") == (you["entity_id"], "You")
    # A sprint job's facts get their subject the same way.
    task = state.create("admin", "Sprint")
    state.update(task, {"memory": {"user.role": "Founder"}})
    for _ in range(2):
        state.complete(state.create("admin", "Sprint"))
    state.complete(task)
    memory.run()
    assert subject(state, memory, "user.role") == (you["entity_id"], "You")


def test_ledger_rows_link_to_their_entities_by_domain_and_email(setup):
    state, memory = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import")],
                                    [("Jane@Birch.example", "birch.example", "Jane Doe", "CTO", "import")]))
    with state.transaction("BEGIN") as db:
        org = db.execute("SELECT entity_id FROM organizations WHERE domain='birch.example'").fetchone()[0]
        person = db.execute("SELECT entity_id FROM contacts WHERE email='jane@birch.example'").fetchone()[0]
        assert lookup(db, "proj", "Birchwood") == lookup(db, "proj", "BIRCH.example") == org
        assert lookup(db, "proj", "jane doe") == lookup(db, "proj", "jane@birch.example") == person
    assert (entity(state, org)["kind"], entity(state, person)["kind"]) == ("organization", "contact")
    # An exact alias in the key, or a name or id given with the fact, finds the same entity.
    assert memory.edit("birchwood.size", "40 people", "user edit")["entity_id"] == org
    assert memory.edit("note.title", "CTO", "user edit", entity="Jane Doe")["entity_id"] == person
    assert memory.edit("note.since", "2024", "user edit", entity=person)["entity_id"] == person
    with pytest.raises(JarvisError):
        memory.edit("note.since", "2024", "user edit", entity=9999)
    # Importing the same rows again links nothing new.
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import")]))
    assert len(Entities(state).list()) == 4  # You, the project, Birchwood and Jane Doe.


def test_older_ledger_rows_and_free_text_entities_are_linked_on_start(tmp_path):
    path = tmp_path / "jarvis.sqlite3"
    state = State(path, "proj")
    Memory(state).edit("partner.city", "Hull", "user edit")
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE organizations (project TEXT NOT NULL, domain TEXT NOT NULL, name TEXT NOT NULL,
                                    source TEXT NOT NULL, PRIMARY KEY(project,domain));
        CREATE TABLE contacts (project TEXT NOT NULL, email TEXT NOT NULL, domain TEXT NOT NULL, name TEXT NOT NULL,
                               role TEXT NOT NULL, source TEXT NOT NULL, PRIMARY KEY(project,email));
        INSERT INTO organizations VALUES('proj','birch.example','Birchwood','old');
        INSERT INTO contacts VALUES('proj','jane@birch.example','birch.example','Jane Doe','CTO','old');
        CREATE TABLE old AS SELECT id,project,key,value,authority,generation,episode_id,valid_from
                            FROM memory_assertions;
        DROP TABLE memory_assertions;
        CREATE TABLE memory_assertions (
            id INTEGER PRIMARY KEY, project TEXT NOT NULL, key TEXT NOT NULL, value TEXT, authority TEXT NOT NULL,
            task_id INTEGER, generation INTEGER NOT NULL, episode_id INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, valid_from TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            entity_id TEXT);
        INSERT INTO memory_assertions(id,project,key,value,authority,generation,episode_id,valid_from,entity_id)
            SELECT id,project,key,value,authority,generation,episode_id,valid_from,'Jane Doe' FROM old;
        DROP TABLE old;
    """)
    db.execute("INSERT INTO memory_assertions(project,key,value,authority,generation,episode_id) "
               "SELECT project,'user.city','York','explicit',generation,episode_id FROM memory_assertions")
    db.execute("UPDATE memory_assertions SET entity_id=NULL WHERE key='user.city'")
    db.commit()
    db.close()
    state = State(path, "proj")
    with state.transaction("BEGIN") as db:
        columns = {row[1]: row[2] for row in db.execute("PRAGMA table_info(memory_assertions)")}
        assert columns["entity_id"] == "INTEGER" and "entity_note" not in columns
        person = db.execute("SELECT entity_id FROM contacts").fetchone()[0]
        assert db.execute("SELECT entity_id FROM organizations").fetchone()[0] == lookup(db, "proj", "birchwood")
        you = lookup(db, "proj", "user")
    assert subject(state, Memory(state), "partner.city") == (person, "Jane Doe")
    assert subject(state, Memory(state), "user.city") == (you, "You")
    # Seeded entities are known names, so there is nothing to compare.
    assert Entities(state, embedder=FakeEmbedder()).compare_new() == []


def test_a_new_name_is_only_suggested_as_a_merge_until_you_decide(setup):
    state, memory = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood Labs", "import")],
                                    [("jsmith@birch.example", "birch.example", "John Smith", "CEO", "import")]))
    embedder = FakeEmbedder()
    entities = Entities(state, embedder=embedder)
    entities.compare_new()  # The imported names are new; they are unlike each other and the seeds.
    assert entities.pending() == []
    jon = memory.edit("jon_smith.phone", "555 0100", "user edit")
    assert jon["entity"] == "jon smith" and entity(state, jon["entity_id"])["kind"] == "other"
    found = entities.compare_new()
    assert len(found) == 1 and entities.compare_new() == []
    [merge] = entities.pending()
    assert (merge["entity_name"], merge["into_name"], merge["alias"], merge["similar_to"], merge["similarity"]) == (
        "jon smith", "John Smith", "jon smith", "john smith", 1.0)
    assert merge_view(merge)["reason"] == "“jon smith” is like “john smith” (100% similar)"
    # Until then the two stay apart.
    assert subject(state, memory, "jon_smith.phone")[1] == "jon smith"

    result = entities.accept(merge["id"])
    assert result["name"] == "John Smith" and entities.pending() == []
    assert subject(state, memory, "jon_smith.phone") == (result["entity_id"], "John Smith")
    assert memory.edit("jon_smith.email", "x@birch.example", "user edit")["entity"] == "John Smith"
    [john] = [row for row in entities.list() if row["name"] == "John Smith"]
    assert john["aliases"] == ["John Smith", "jon smith", "jsmith@birch.example"]
    assert john["merged"] == [jon["entity_id"]]
    with pytest.raises(JarvisError):
        entities.accept(merge["id"])


def test_a_dismissed_merge_is_not_suggested_again(setup):
    state, memory = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import")]))
    entities = Entities(state, embedder=FakeEmbedder())
    entities.compare_new()
    memory.edit("note.size", "40", "user edit", entity="Birchwood Labs")
    entities.compare_new()
    [merge] = entities.pending()
    assert (merge["entity_name"], merge["into_name"]) == ("Birchwood Labs", "Birchwood")
    assert entities.dismiss(merge["id"])["status"] == "dismissed"
    memory.edit("note.size", "41", "user edit", entity="birchwood labs")  # The same name: no new entity.
    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("UPDATE entities SET compared=0")
    entities.compare_new()
    assert entities.pending() == []


def test_without_the_embedding_model_new_names_wait_to_be_compared(setup):
    state, memory = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import")]))
    memory.edit("note.size", "40", "user edit", entity="Birchwood Labs")
    assert Entities(state, embedder=FakeEmbedder(available=False)).compare_new() == []
    embedder = FakeEmbedder()
    assert len(Entities(state, embedder=embedder).compare_new()) == 1
    assert ["birch.example"] not in embedder.calls and "birch.example" not in embedder.calls[0]  # Never compared.
    # Embeddings are kept, so the next comparison embeds only names it has not seen.
    memory.edit("note.size", "41", "user edit", entity="Elm Street Bakery")
    Entities(state, embedder=embedder).compare_new()
    assert embedder.calls[-1] == ["elm street bakery"]


def test_names_are_embedded_again_when_the_embedding_model_changes(setup):
    state, memory = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import")]))
    Entities(state, embedder=FakeEmbedder()).compare_new()
    memory.edit("note.size", "40", "user edit", entity="Birchwood Labs")
    renamed = FakeEmbedder(model_name="other-names")
    assert len(Entities(state, embedder=renamed).compare_new()) == 1
    assert "birchwood" in renamed.calls[0] and "birchwood labs" in renamed.calls[0]  # Old names too, not just the new.


def test_a_ledger_name_another_entity_holds_is_suggested_not_joined(setup):
    state, _ = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import"), ("birch.test", "Birchwood", "import")]))
    entities = Entities(state)
    [merge] = entities.pending()
    assert (merge["entity_name"], merge["into_name"], merge["similarity"]) == ("Birchwood", "Birchwood", 1.0)
    assert merge_view(merge)["reason"] == "Both are called “birchwood”"
    with state.transaction("BEGIN") as db:
        assert lookup(db, "proj", "birch.test") != lookup(db, "proj", "birch.example")


def test_you_stay_the_entity_others_merge_into(setup):
    state, memory = setup
    me = memory.edit("myself.age", "40", "user edit")
    with state.transaction("BEGIN IMMEDIATE") as db:
        you = lookup(db, "proj", "user")
        db.execute("INSERT INTO entity_merges(project,entity_id,into_id,alias,similar_to,similarity) "
                   "VALUES('proj',?,?,'user','myself',0.8)", (you, me["entity_id"]))
    [merge] = Entities(state).pending()
    assert Entities(state).accept(merge["id"])["entity_id"] == you
    assert subject(state, memory, "myself.age") == (you, "You")


def test_alias_matching_ignores_case_spacing_and_underscores():
    assert alias_key("  Acme_Corp ") == alias_key("acme  corp") == "acme corp"
    assert alias_key("Jane@Birch.example") == "jane@birch.example"


def test_subject_to_object_entity_edges_and_merges(setup):
    state, memory = setup
    Ledger(state).import_json(batch([("birch.example", "Birchwood", "import")],
                                    [("jane@birch.example", "birch.example", "Jane Doe", "CTO", "import")]))
    employer = memory.edit("user.employer", "Works at Birchwood", "user edit", object_entity="Birchwood")
    leader = memory.edit("birchwood.leader", "Jane Doe", "user edit", entity="Birchwood", object_entity="Jane Doe")
    memory.edit("birchwood.rumor", "Cedar Labs", "web import", entity="Birchwood", object_entity="Cedar Labs",
                taint_level="untrusted", confidence=0.4)

    edges = memory.edges("Birchwood")
    assert {(edge["key"], edge["direction"], edge["entity"], edge["object_entity"]) for edge in edges} == {
        ("user.employer", "incoming", "You", "Birchwood"),
        ("birchwood.leader", "outgoing", "Birchwood", "Jane Doe"),
    }
    assert [edge["key"] for edge in memory.edges("Birchwood", direction="outgoing")] == ["birchwood.leader"]
    assert [edge["key"] for edge in memory.edges("Birchwood", direction="incoming")] == ["user.employer"]
    assert len(memory.edges("Birchwood", include_untrusted=True)) == 3
    assert memory.edges("Unknown Corp") == []
    assert not any(e["name"] == "Unknown Corp" for e in Entities(state).list())
    assert employer["object_entity_id"] == leader["entity_id"]

    # An edge pointing to an entity that later merges into Birchwood still resolves to Birchwood.
    memory.edit("project.vendor", "Birchwood Labs", "user edit", object_entity="Birchwood Labs")
    Entities(state, embedder=FakeEmbedder()).compare_new()
    [merge] = Entities(state).pending()
    Entities(state).accept(merge["id"])
    incoming_keys = {edge["key"] for edge in memory.edges("Birchwood", direction="incoming")}
    assert incoming_keys == {"user.employer", "project.vendor"}
