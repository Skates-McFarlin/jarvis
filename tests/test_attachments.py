"""Files attached in the composer reach the model, stay on this computer, and are never dropped without a word."""

import os
import zipfile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from jarvis import attachments
from jarvis.context_budget import estimate_json_tokens, estimate_tokens, fit_attachments
from jarvis.document_extract import DocumentError
from jarvis.tool_flow import ToolFlow
from tests.test_artifacts import held_reply
from tests.test_window_features import qapp, send, settle, texts, until, window  # noqa: F401 (fixtures)


@pytest.fixture()
def asked(window, monkeypatch):
    """Every model request, and a failure if anything looks on the web."""
    def searched(*_args, **_kwargs):
        raise AssertionError("searched the web")

    monkeypatch.setattr(ToolFlow, "lookup_web", searched)
    monkeypatch.setattr(ToolFlow, "web_search", searched)
    requests = []

    def reply(messages):
        requests.append("\n".join(str(m["content"]) for m in messages))
        return f"reply {len(requests)}"

    window.reply = reply
    return requests


@pytest.fixture()
def terms(tmp_path):
    path = tmp_path / "Example-Terms.csv"
    path.write_text("clause,value\nbreak fee,4711 maples\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("question", ["Search for recent news relevant to this",
                                      "Find all donut shops near these and save them to a list"])
def test_attached_text_reaches_the_model_and_is_not_searched_for(window, qapp, asked, terms, question):
    window.composer.addAttachmentPath(str(terms))
    assert window.composer.attachments == [{"name": terms.name, "path": str(terms)}]
    send(window, qapp, question)
    assert len(asked) == 1 and "4711 maples" in asked[0]
    assert texts(window)[0] == f"{question}\n\n[Attached: {terms.name}]" and "reply 1" in texts(window)[1]
    assert window.composer.attachments == [] and window.composer.text == ""


def test_a_file_that_cannot_be_read_stops_the_message(window, qapp, asked, terms, tmp_path):
    composer, shown = window.composer, []
    window.session.app_state.showBanner = lambda text, kind="info": shown.append((text, kind))
    composer.addAttachmentPath(str(terms))
    composer.addAttachmentPath(str(tmp_path / "gone.txt"))
    send(window, qapp, "Summarize these")
    assert asked == [] and texts(window) == []
    assert composer.text == "Summarize these" and len(composer.attachments) == 2
    assert "gone.txt" in shown[0][0] and shown[0][1] == "warning"
    (tmp_path / "gone.txt").write_text("8822 birches", encoding="utf-8")
    composer.addAttachmentPath(str(tmp_path / "gone.txt"))
    composer.send()
    settle(window, qapp)
    assert len(asked) == 1 and "4711 maples" in asked[0] and "8822 birches" in asked[0]


def test_files_sent_during_a_reply_wait_for_their_own_turn(window, qapp, terms):
    started, go, asked = held_reply(window)
    composer = window.composer
    composer.setText("Tell me about maples")
    composer.send()
    until(qapp, started.is_set)
    composer.addAttachmentPath(str(terms))
    composer.setText("Summarize this")
    composer.send()
    assert [item["kind"] for item in composer.queue] == ["follow_up"] and terms.name in composer.queue[0]["text"]
    composer.editQueued(composer.queue[0]["id"])
    assert composer.text == "Summarize this" and [item["name"] for item in composer.attachments] == [terms.name]
    composer.send()
    go.set()
    until(qapp, lambda: len(texts(window)) == 4 and not composer.queue)
    settle(window, qapp)
    assert len(asked) == 2 and "4711 maples" in str(asked[1])


def test_stopping_gives_waiting_files_back(window, qapp, terms):
    started, go, _ = held_reply(window)
    composer = window.composer
    composer.setText("Tell me about maples")
    composer.send()
    until(qapp, started.is_set)
    composer.addAttachmentPath(str(terms))
    composer.send()
    composer.cancel()
    go.set()
    settle(window, qapp)
    assert composer.text == "" and [item["name"] for item in composer.attachments] == [terms.name]


def test_edit_and_regenerate_send_the_files_again(window, qapp, asked, terms):
    composer, transcript = window.composer, window.chat.transcriptModel
    composer.addAttachmentPath(str(terms))
    send(window, qapp, "Summarize this")
    window.chat.regenerateMessage(transcript.message_at(1).uid)
    settle(window, qapp)
    assert len(asked) == 2 and "4711 maples" in asked[1]
    window.chat.editMessage(transcript.message_at(0).uid)
    assert composer.text == "Summarize this" and len(composer.attachments) == 1
    send(window, qapp, "Shorten this")
    assert len(asked) == 3 and "4711 maples" in asked[2]

    # The text is not saved, so a chat opened again cannot repeat the turn without the file.
    window.chat.openConversation(window.chat.activeTaskId)
    composer._sent_files.clear()
    window.chat.regenerateMessage(transcript.message_at(1).uid)
    settle(window, qapp)
    assert len(asked) == 3
    window.chat.editMessage(transcript.message_at(0).uid)
    assert composer.text == "Shorten this" and composer.attachments == []


def test_reading_reports_what_it_cannot_read(tmp_path):
    word = tmp_path / "a.docx"
    with zipfile.ZipFile(word, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
                                              '2006/main"><w:body><w:p><w:r><w:t>Maples</w:t></w:r></w:p></w:body>'
                                              '</w:document>')
    assert attachments.read_text(word) == "[paragraph 1]\nMaples"
    for name, data, code in (("a.png", b"\x89PNG\0\xff", "unreadable"), ("b.txt", b" \n", "no_text"),
                             ("c.pdf", b"not a pdf", "corrupt"),
                             ("d.log", b"x" * (attachments.MAX_TEXT_BYTES + 1), "size_limit")):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(DocumentError) as refused:
            attachments.read_text(tmp_path / name)
        assert refused.value.code == code
    with pytest.raises(DocumentError):
        attachments.read_text(tmp_path)


@pytest.mark.parametrize("unit", ["The quick brown fox jumps over the dog. ", '"a","b","c"\n', 'def f():\n\treturn "x"\n'])
def test_a_long_attachment_is_shortened_not_dropped(unit):
    fitted, shortened = fit_attachments([{"name": "long.txt", "text": unit * 2000}], 1000)
    assert shortened and fitted[0]["text"].startswith(unit[:8].strip())
    assert estimate_json_tokens(fitted) <= 1000


def test_one_long_word_is_estimated_quickly():
    assert estimate_tokens("x" * 1_000_000) == 250_000  # Took hours when each character restarted the scan.
