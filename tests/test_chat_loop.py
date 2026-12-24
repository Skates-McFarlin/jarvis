"""The chat's tool loop: the model chooses tools, and code keeps every limit."""

import json
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from jarvis.config import EXPANDED_HARNESS
from jarvis.desktop_turn import DesktopTurn
from jarvis.errors import make_runtime_failure_error
from jarvis.memory import Memory
from jarvis.pc_info import read_pc
from jarvis.run_store import ApprovalPending
from jarvis.runtime import Result
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns, WebTurn
from jarvis.web_search import source_id
from tests.evals.chat_tools_eval import StandInMail, StandInWeb, StandInWindows
from tests.test_honesty_and_safety import AgentCase, Scripted, call, say

PAGE = "https://reference.example.org/answer"


def quote(text):
    return say(json.dumps({"assessment": "answer", "claims": [{"source_id": source_id(PAGE), "quote": text}]}))


FOUND = quote("The confirmed answer today is Bluebird 42.")


class LoopCase(AgentCase):
    def chat(self, *replies, mail=False, search=None, **config):
        self.config = replace(self.config, harness=EXPANDED_HARNESS, context=24576, search={
            **self.config.search, "privacy_check": False, **(search or {})}, **config)
        self.runtime, self.web = Scripted(self.config.endpoints["llama"], replies), StandInWeb()
        self.tools_seen = []
        generate = self.runtime.generate

        def keep_tools(messages, *args, **kwargs):
            self.tools_seen.append([item["function"]["name"] for item in kwargs.get("tools") or ()])
            return generate(messages, *args, **kwargs)

        self.runtime.generate = keep_tools
        self.task = self.state.create("admin", "Goal")
        self.windows = StandInWindows()
        self.enterContext(patch("jarvis.pc_apps.shared_control", lambda: self.windows))
        self.enterContext(patch("jarvis.tool_flow.FastmailMcpClient.from_config",
                                lambda _config: StandInMail() if mail else None))
        return Turns(self.config, self.state, self.runtime, web=self.web)

    def ask(self, turns, text, answer=False, **options):
        def confirm(request):
            self.asked.append(request)
            return answer

        return turns.ask(self.task, text, "auto", **{"confirm": confirm} | options)

    def used(self):
        return [event["names"][0] for event in self.state.tool_events(self.task) if event["stage"] == "outcome"]


class ChoosingTests(LoopCase):
    def test_a_direct_answer_uses_no_tool_and_is_saved(self):
        turns = self.chat(say("The sky scatters blue light."))
        self.assertEqual(self.ask(turns, "Why is the sky blue?").text, "The sky scatters blue light.")
        self.assertEqual(self.used(), [])
        self.assertIn("web_search", self.tools_seen[0])
        self.assertIn("pc_info", self.tools_seen[0])
        self.assertEqual(self.state.snapshot(self.task, 5)[2][0]["final_text"], "The sky scatters blue light.")

    def test_a_question_about_the_computer_is_read_from_windows(self):
        turns = self.chat(call("pc_info", topics=["memory"]), say("It has 32 GB."))
        with patch("jarvis.chat_loop.read_pc", return_value={"memory": {"installed_gb": 32}}):
            self.assertEqual(self.ask(turns, "How much RAM does this PC have?").text, "It has 32 GB.")
        self.assertEqual(self.used(), ["pc_info"])
        self.assertIn("installed_gb", self.runtime.seen[1][-1]["content"])

    def test_one_search_is_answered_with_checked_quotes(self):
        turns = self.chat(call("web_search", query="RTX 5090 price"), FOUND)
        reply = self.ask(turns, "How much is an RTX 5090?")
        self.assertIsInstance(reply, WebTurn)
        self.assertIn("Bluebird 42", reply.text)
        self.assertEqual(self.web.queries, ["RTX 5090 price"])

    def test_a_search_with_other_tools_goes_back_to_the_model_and_keeps_its_sources(self):
        turns = self.chat(call("pc_info", topics=["graphics"]), call("web_search", query="RTX 4060 driver"),
                          say("The answer is Bluebird 42."))
        reply = self.ask(turns, "Is my graphics driver current?")
        self.assertEqual([item["url"] for item in reply.citations], [PAGE])

    def test_a_follow_up_sees_the_earlier_search(self):
        turns = self.chat(call("web_search", query="RTX 5090 price"), FOUND, say("As I said, Bluebird 42."))
        self.ask(turns, "How much is an RTX 5090?")
        self.ask(turns, "Say that again?")
        prompt = json.dumps(self.runtime.seen[-1])
        self.assertIn("searched the web for", prompt)
        self.assertIn("Bluebird 42", prompt)
        self.assertNotIn(PAGE, prompt)

    def test_the_window_saves_a_search_once_and_keeps_its_links(self):
        turns = self.chat(call("web_search", query="RTX 5090 price"), FOUND)
        turn = DesktopTurn(turns, self.task, "How much is an RTX 5090?", mode="auto")
        turn.thread.join(20)
        self.assertFalse(turn.error)
        with self.state.transaction("BEGIN") as db:
            self.assertEqual(db.execute("SELECT count(*) FROM turns").fetchone()[0], 1)
            self.assertIn(PAGE, db.execute("SELECT * FROM desktop_references").fetchone()[1])
        self.assertEqual(len(self.state.snapshot(self.task, 5)[2]), 1)

    def test_a_message_that_is_a_search_by_its_words_still_searches_at_once(self):
        turns = self.chat(FOUND)
        self.ask(turns, "Search the web for sourdough tips")
        self.assertEqual(self.web.queries, ["sourdough tips"])
        self.assertEqual(len(self.state.snapshot(self.task, 5)[2]), 1)

    def test_small_models_and_tool_free_surfaces_keep_plain_chat(self):
        for options, extra in (({"harness": None}, {}), ({}, {"tool_mode": "off"})):
            with self.subTest(options=options):
                turns = self.chat(say("Hello."))
                if "harness" in options:
                    turns.config = replace(turns.config, harness=type(EXPANDED_HARNESS)())
                self.ask(turns, "Hello there", **extra)
                self.assertEqual(self.tools_seen[0], [])


class LimitTests(LoopCase):
    def test_a_search_is_not_offered_when_it_is_off(self):
        for text, options, search in (("Is it out yet?", {"online": False}, {}), ("Is it out yet?", {}, {"provider": "off"}),
                                      ("Is it out yet?", {}, {"automatic": False}),
                                      ("Don't search the web. Is it out yet?", {}, {})):
            with self.subTest(text=text, options=options, search=search):
                turns = self.chat(say("I have not checked."), search=search)
                self.ask(turns, text, **options)
                self.assertNotIn("web_search", self.tools_seen[0])

    def test_a_search_with_words_from_mail_asks_first(self):
        turns = self.chat(call("email_search", query="Dana"), call("web_search", query="Dana Reed Friday noon"),
                          say("I did not search."), mail=True)
        self.ask(turns, "Who is she and what does she want?")
        self.assertEqual(self.web.queries, [])
        self.assertIn("Dana Reed Friday noon", self.asked[0].details)

    def test_a_search_with_a_saved_fact_asks_first_and_the_users_own_words_do_not(self):
        turns = self.chat(call("web_search", query="weather Birchwood tomorrow"), say("I did not search."),
                          call("web_search", query="weather Birchwood"), FOUND)
        Memory(self.state).edit("preference.home_town", "Birchwood", "user_edit")
        self.ask(turns, "Will I need an umbrella?")
        self.assertEqual((self.web.queries, len(self.asked)), ([], 1))
        self.ask(turns, "Look at the weather for Birchwood then, will you")
        self.assertEqual((self.web.queries, len(self.asked)), (["weather Birchwood"], 1))

    def test_private_details_never_reach_a_search(self):
        turns = self.chat(call("web_search", query="is dana@example.com a scam"), say("I can't search for that."))
        self.ask(turns, "Is dana@example.com a scam?", answer=True)
        self.assertEqual(self.web.queries, [])

    def test_a_file_the_model_wants_to_save_asks_first(self):
        turns = self.chat(call("draft_create", name="a.md", content="Hi"), say("I did not save it."),
                          call("draft_create", name="a.md", content="Hi"), say("Saved."))
        self.ask(turns, "Could you keep that for me?")
        self.assertEqual(self.asked[0].tool, "draft_create")
        self.assertEqual(self.used(), ["draft_create"])
        self.ask(turns, "Could you keep it after all?", answer=True)
        self.assertEqual(self.state.tool_events(self.task)[-1]["code"], "created")

    def test_one_approval_does_not_cover_the_next_write(self):
        turns = self.chat(call("email_search", query="x"), call("web_search", query="purple elephants"),
                          call("draft_create", name="b.md", content="Hi"), say("Done."), mail=True)
        self.ask(turns, "Sort this out for me", answer=True)
        self.assertEqual([request.tool for request in self.asked], ["web_search", "draft_create"])

    def test_plan_mode_offers_no_tool_that_writes(self):
        turns = self.chat(say('{"action": "answer", "arguments": {}}'), say("It scatters."), mail=True)
        self.state.set_plan_mode(self.task, True)
        self.assertEqual(self.ask(turns, "Why is the sky blue?").text, "It scatters.")
        self.assertIn("email_search", self.tools_seen[-1])
        self.assertFalse({"draft_create", "email_draft_create"} & {name for seen in self.tools_seen for name in seen})

    def test_a_resumed_write_still_asks(self):
        from jarvis.run_store import LocalSteps

        turns, run = self.chat(call("draft_create", name="a.md", content="Hi")), LocalSteps()
        with self.assertRaises(ApprovalPending):
            self.ask(turns, "Could you keep that for me?", run=run,
                     confirm=lambda _request: (_ for _ in ()).throw(ApprovalPending("r1", "Create a.md")))
        with self.assertRaises(ToolError) as caught:
            self.ask(turns, "Could you keep that for me?", run=run)
        self.assertEqual(caught.exception.code, "confirmation_denied")
        self.assertEqual(list((self.temp / "drafts").iterdir()), [])

    def test_a_run_without_a_window_stops_at_the_approval(self):
        turns = self.chat(call("draft_create", name="a.md", content="Hi"))

        def park(_request):
            raise ApprovalPending("r1", "Create a.md")

        with self.assertRaises(ApprovalPending):
            self.ask(turns, "Could you keep that for me?", confirm=park)


class FileTests(LoopCase):
    def files(self, *replies, **options):
        self.down = self.temp / "Downloads"
        self.down.mkdir(exist_ok=True)
        (self.down / "report.txt").write_text("Sales rose 4 percent.", encoding="utf-8")
        (self.down / "cat.jpg").write_bytes(b"x")
        turns = self.chat(*replies, files={"folders": [str(self.down)]}, **options)
        self.enterContext(patch("jarvis.pc_files.recycle", lambda path: path.unlink()))
        return turns

    MOVE = call("change_files", changes=[{"action": "move", "path": "Downloads/cat.jpg", "to": "Downloads/Photos"}])

    def test_files_are_found_and_read_without_asking(self):
        turns = self.files(call("find_files", folder="Downloads"), call("read_document", path="Downloads/report.txt"),
                           say("Sales rose 4 percent."))
        self.ask(turns, "What does the report in my Downloads folder say?")
        self.assertEqual((self.used(), self.asked), (["find_files", "read_document"], []))
        self.assertIn("report.txt", self.runtime.seen[1][-1]["content"])

    def test_a_change_shows_the_whole_list_and_waits_for_a_yes(self):
        turns = self.files(self.MOVE, say("I did not move it."), self.MOVE, say("Moved."))
        self.ask(turns, "Put the photos in my Downloads into a folder")
        self.assertIn("Move  Downloads/cat.jpg  →  Downloads/Photos/cat.jpg", self.asked[0].details)
        self.assertTrue((self.down / "cat.jpg").exists())
        self.ask(turns, "Yes, move the photos in Downloads now", answer=True)
        self.assertTrue((self.down / "Photos" / "cat.jpg").exists())

    def test_each_set_of_changes_asks_again(self):
        turns = self.files(self.MOVE, call("change_files", changes=[{"action": "delete", "path": "Downloads/report.txt"}]),
                           say("Done."))
        self.ask(turns, "Tidy my Downloads folder", answer=True)
        self.assertEqual([request.tool for request in self.asked], ["change_files"] * 2)

    def test_a_photo_without_a_date_is_not_passed_off_as_dated(self):
        turns = self.files(call("change_files", changes=[
            {"action": "rename", "path": "Downloads/cat.jpg", "to": "{date}"}]), say("Renamed by file date."))
        self.ask(turns, "Rename the photo in Downloads by date taken", answer=True)
        self.assertIn("do not record when they were taken", self.asked[0].details)
        self.assertIn("do not record when they were taken", self.runtime.seen[1][-1]["content"])

    def test_undo_asks_and_takes_it_back(self):
        turns = self.files(self.MOVE, say("Moved."), call("undo_file_changes"), say("Undone."))
        self.ask(turns, "Move the photo in Downloads", answer=True)
        self.ask(turns, "Undo that", answer=True)
        self.assertIn("Downloads/Photos/cat.jpg  →  Downloads/cat.jpg", self.asked[1].details)
        self.assertTrue((self.down / "cat.jpg").exists())

    def test_plan_mode_and_settings_take_the_change_tools_away(self):
        turns = self.files(say('{"action": "answer", "arguments": {}}'), self.MOVE, say("Plan mode is on."))
        self.state.set_plan_mode(self.task, True)
        self.ask(turns, "Move the photo in my Downloads", answer=True)
        self.assertIn("find_files", self.tools_seen[-1])
        self.assertNotIn("change_files", self.tools_seen[-1])
        self.assertTrue((self.down / "cat.jpg").exists())
        turns = self.files(say("No."))
        turns.config = replace(turns.config, files={"enabled": False})
        self.ask(turns, "Move the photo in my Downloads")
        self.assertNotIn("find_files", self.tools_seen[-1])

    def test_a_search_with_words_from_a_file_asks_first(self):
        turns = self.files(call("read_document", path="Downloads/report.txt"),
                           call("web_search", query="sales rose percent"), say("I did not search."))
        self.ask(turns, "Check the report in my Downloads")
        self.assertEqual((self.web.queries, [request.tool for request in self.asked]), ([], ["web_search"]))

    def test_a_resumed_change_that_was_cut_off_is_not_made_twice(self):
        from jarvis.run_store import LocalSteps

        turns, run = self.files(self.MOVE), LocalSteps()
        with patch("jarvis.pc_files.PcFiles._log", autospec=True, side_effect=_stop_after_first_change()):
            with self.assertRaises(KeyboardInterrupt):
                self.ask(turns, "Move the photo in Downloads", answer=True, run=run)
        self.assertTrue((self.down / "Photos").exists())
        run.resumed = True
        reply = self.ask(turns, "Move the photo in Downloads", answer=True, run=run)
        self.assertIn("Jarvis was closed", reply.display_text())
        self.assertEqual(len(self.asked), 1)
        self.assertTrue((self.down / "cat.jpg").exists())

    def test_a_question_with_the_word_today_about_my_folder_is_not_searched_on_the_web(self):
        turns = self.files(call("find_files", folder="Downloads", changed_within_days=1), say("Two files."))
        self.ask(turns, "What is the latest version of the schedule in my Downloads folder today?")
        self.assertEqual((self.web.queries, self.used()), ([], ["find_files"]))


class AppTests(LoopCase):
    def use(self, text, *calls, answer=False, **options):
        turns = self.chat(*calls, say("Done."), **options)
        self.ask(turns, text, answer=answer)
        return json.dumps(self.runtime.seen[-1][-1])

    def test_an_app_the_user_names_opens_at_once(self):
        self.use("Open the calculator", call("control_app", action="open", app="Calculator"))
        self.assertEqual((self.windows.did, self.asked), ([("open", "Calculator")], []))

    def test_an_app_the_user_did_not_name_asks_first(self):
        for text in ("I need to do some sums", "What does the calculator in my drawer cost?"):
            with self.subTest(text=text):
                self.asked.clear()
                seen = self.use(text, call("control_app", action="open", app="Calculator"))
                self.assertEqual((self.windows.did, len(self.asked)), ([], 1))
                self.assertIn("confirmation_denied", seen)

    def test_closing_always_asks_and_lists_every_window(self):
        self.use("Close Chrome", call("control_app", action="close", app="Chrome"))
        self.assertEqual(self.windows.did, [])
        for title in ("News - Google Chrome", "Recipes - Google Chrome"):
            self.assertIn(title, self.asked[0].details)
        self.assertNotIn("Notepad", self.asked[0].details)
        self.use("Close Chrome", call("control_app", action="close", app="Chrome"), answer=True)
        self.assertEqual(len(self.windows.did), 2)

    def test_one_window_can_be_closed_by_its_title(self):
        self.use("Close the recipes", call("control_app", action="close", app="Google Chrome", title="Recipes"), answer=True)
        self.assertEqual(self.windows.did, [("close", "Recipes - Google Chrome")])

    def test_a_window_that_asks_to_save_is_reported_as_open(self):
        with patch.object(StandInWindows, "ask_to_close", return_value=True), patch("jarvis.pc_apps.CLOSE_SECONDS", 0.05):
            seen = self.use("Close Notepad", call("control_app", action="close", app="Notepad"), answer=True)
        self.assertIn("still_open", seen)
        self.assertIn("never forces", seen)

    def test_a_window_that_was_replaced_after_the_yes_is_left_alone(self):
        def swap(request):
            self.windows.owner = lambda handle: 99
            return True

        turns = self.chat(call("control_app", action="close", app="Notepad"), say("Done."))
        self.ask(turns, "Close Notepad", confirm=swap)
        self.assertEqual(self.windows.did, [])

    def test_switching_does_not_ask(self):
        self.use("Go to my shopping list", call("control_app", action="switch", app="Notepad"))
        self.assertEqual((self.windows.did, self.asked), ([("switch", "shopping.txt - Notepad")], []))

    def test_an_app_without_a_window_is_not_said_to_be_open(self):
        with patch.object(StandInWindows, "open_app"), patch("jarvis.pc_apps.OPEN_SECONDS", 0.05):
            seen = self.use("Open Paint", call("control_app", action="open", app="Paint"))
        self.assertIn("Do not say that it is open", seen)

    def test_unknown_apps_and_closed_apps_are_explained(self):
        self.assertIn("Similar apps: Calculator", self.use(
            "Open the calculater", call("control_app", action="open", app="Calculater")))
        self.assertIn("has no open window", self.use("Close Paint", call("control_app", action="close", app="Paint")))

    def test_window_titles_do_not_leave_without_asking(self):
        self.use("What am I looking at?", call("list_windows"), call("web_search", query="shopping recipes"))
        self.assertEqual((self.web.queries, [request.tool for request in self.asked]), ([], ["web_search"]))

    def test_plan_mode_and_settings_take_the_control_away(self):
        turns = self.chat(say('{"action": "answer", "arguments": {}}'), say("No."))
        self.state.set_plan_mode(self.task, True)
        self.ask(turns, "Close Chrome")
        self.assertIn("list_windows", self.tools_seen[-1])
        self.assertNotIn("control_app", self.tools_seen[-1])
        self.use("Close Chrome", apps={"enabled": False})
        self.assertNotIn("list_windows", self.tools_seen[-1])

    def test_a_resumed_close_still_asks(self):
        from jarvis.run_store import LocalSteps

        turns, run = self.chat(call("control_app", action="close", app="Notepad")), LocalSteps()
        with self.assertRaises(ApprovalPending):
            self.ask(turns, "Close Notepad", run=run,
                     confirm=lambda _request: (_ for _ in ()).throw(ApprovalPending("r1", "Close Notepad")))
        with self.assertRaises(ToolError):
            self.ask(turns, "Close Notepad", run=run)
        self.assertEqual(self.windows.did, [])


def _stop_after_first_change():
    from jarvis.pc_files import PcFiles

    log = PcFiles._log

    def write(self, entry):
        log(self, entry)
        if "done" in entry:
            raise KeyboardInterrupt

    return write


class HonestyTests(LoopCase):
    def test_a_claimed_search_is_sent_back_and_can_become_a_real_one(self):
        turns = self.chat(say("I searched the web and found nothing."), call("web_search", query="iPhone 18"), FOUND)
        self.assertIn("Bluebird", self.ask(turns, "Is the iPhone 18 out yet?").text)

    def test_a_purchase_is_never_answered_with_search_results_alone(self):
        turns = self.chat(call("web_search", query="AA batteries"), say("I can't place orders. A page lists Bluebird 42."))
        self.assertTrue(self.ask(turns, "Can you order AA batteries from Amazon?").text.startswith("I can't place orders"))

    def test_a_repeated_claim_is_corrected(self):
        turns = self.chat(*[say("I searched the web and found nothing.")] * 2)
        self.assertTrue(self.ask(turns, "Is the iPhone 18 out yet?").text.startswith("No web search ran"))

    def test_a_real_mail_search_is_not_taken_for_a_web_search(self):
        turns = self.chat(call("email_search", query="plumber"), say("I searched your inbox. He wrote on Tuesday."), mail=True)
        self.assertEqual(self.ask(turns, "Did the plumber email me?").text, "I searched your inbox. He wrote on Tuesday.")
        turns = self.chat(call("email_search", query="plumber"), *[say("I searched the web for him too.")] * 2, mail=True)
        self.assertTrue(self.ask(turns, "Did the plumber email me?").text.startswith("No web search ran"))

    def test_a_claimed_action_is_sent_back(self):
        turns = self.chat(say("Done! I've set a reminder for 9 am."), say("I can't set reminders."))
        self.assertEqual(self.ask(turns, "Remind me at 9 to call").text, "I can't set reminders.")

    def test_a_failed_tool_is_reported_and_the_turn_goes_on(self):
        turns = self.chat(call("email_read", query="nobody"), say("I could not find that email."), mail=True)
        with patch.object(StandInMail, "read_with_id", side_effect=ToolError("not_found", "No emails match.")):
            self.assertEqual(self.ask(turns, "And what did he say?").text, "I could not find that email.")
        self.assertIn("not_found", self.runtime.seen[1][-1]["content"])

    def test_an_unknown_tool_and_unreadable_arguments_do_not_end_the_turn(self):
        broken = call("pc_info")
        broken.tool_calls[0]["function"]["arguments"] = '{"topics": '
        turns = self.chat(call("open_app", name="calc"), broken, say("I can't do that."))
        self.assertEqual(self.ask(turns, "Open the calculator").text, "I can't do that.")

    def test_a_model_that_never_stops_calling_tools_is_stopped(self):
        turns = self.chat(*[call("pc_info", topics=["battery"])] * 7, say("80 percent."))
        self.assertEqual(self.ask(turns, "How is my battery?").text, "80 percent.")

    def test_too_long_a_prompt_is_shortened(self):
        turns = self.chat(call("email_search", query="x"), say("Two emails."), mail=True)
        generate, calls = self.runtime.generate, []

        def overflow_second(messages, *args, **kwargs):
            calls.append(len(json.dumps(messages)))
            if len(calls) == 2:
                raise make_runtime_failure_error("context_overflow", detail="too long")
            return generate(messages, *args, **kwargs)

        self.runtime.generate = overflow_second
        with patch.object(StandInMail, "search", return_value="mail " * 2000):
            self.assertEqual(self.ask(turns, "Anything new for me?").text, "Two emails.")
        self.assertLess(calls[2], calls[1])

    def test_a_failed_server_falls_back_to_plain_chat(self):
        turns = self.chat(say("Hello."))
        generate, failed = self.runtime.generate, []

        def fail_once(*args, **kwargs):
            if not failed:
                failed.append(True)
                raise make_runtime_failure_error("backend_crash", detail="gone")
            return generate(*args, **kwargs)

        self.runtime.generate = fail_once
        self.assertEqual(self.ask(turns, "Hello there").text, "Hello.")

    def test_stop_ends_the_turn_and_saves_nothing(self):
        cancel = Event()
        turns = self.chat(Result(canceled=True))
        cancel_reply = self.ask(turns, "Hello there", cancel=cancel)
        self.assertTrue(cancel_reply.canceled)
        self.assertEqual(self.state.snapshot(self.task, 5)[2], [])


class PcInfoTests(unittest.TestCase):
    def test_it_reads_this_computer(self):
        facts = read_pc()
        self.assertNotIn("programs", facts)
        self.assertGreater(facts["memory"]["installed_gb"], 0)
        self.assertTrue(facts["disks"])
        self.assertTrue(read_pc(["programs"])["programs"])

    def test_one_unreadable_part_does_not_hide_the_rest(self):
        with patch.dict("jarvis.pc_info._READERS", {"disks": lambda: 1 / 0}):
            facts = read_pc(["disks", "battery"])
        self.assertIn("error", facts["disks"])
        self.assertIn("battery", facts)


if __name__ == "__main__":
    unittest.main()
