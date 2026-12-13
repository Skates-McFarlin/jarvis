"""Answer simple spoken requests from Python, without the language model.

A request runs here in one of two ways. Either all of it matches a known phrase, or it names one command in other
words, contains nothing the command does not explain, and System One agrees that this is what was asked. System One
only checks the one command the words point to: as a free choice between commands it is unreliable on short phrases.
Everything else goes to the model as before, so a miss costs time, not a wrong action.

Lookups only read. Opening an app or changing a window is refused in plan mode, and needs approval on screen when the
open microphone picked the request up, because it may not have been the user speaking."""

import ctypes as ct
import re
from ctypes import wintypes as w
from datetime import datetime
from threading import Thread
from time import sleep

from .config import JarvisError
from .hardware import gpu_snapshot
from .hardware_probe import probe_system_ram
from .tool_schema import ToolError
from .window_control import WindowControl


MAX_WORDS = 12
CONFIRM = 0.85  # System One probability needed for a request in other words.

LEAD = re.compile(r"^(?:hey|hi|ok|okay|um|uh|so|and|now|just|please|jarvis|(?:can|could|would|will) you(?: please)?|"
                  r"go ahead and|(?:i want|i would like) you to)\s+")
TAIL = re.compile(r"\s+(?:please|for me|right now|now|thanks|thank you|jarvis)$")
STOP = re.compile(r"(?:(?:stop|cancel)(?: (?:it|that|talking|speaking|please))*|(?:be )?quiet|hush|shush|shut up|"
                  r"never ?mind|(?:that is |that will be )?enough|that is all)")
TELL = r"(?:(?:tell|give) me |do you know |what is |what are |check |show me )?"
COMPUTER = r"(?:(?:my|the|this|your) )?(?:computer|pc|laptop|machine|system)"
WINDOW = r"(?:it|this|that|(?:this|that|the|my|the current|the active) (?:window|app))"

# name: (whole requests, words that point to it, what System One is asked to confirm)
QUESTIONS = {
    "time": (rf"(?:do you know )?what time (?:is it|it is)|{TELL}(?:the )?(?:current )?time(?: is it| it is)?|"
             r"(?:have you )?got the time",
             r"\b(?:what|the) time\b", "The user is asking for the current time."),
    "date": (rf"{TELL}(?:the |today s )?(?:current )?date(?: is it| it is)?(?: today)?|what is today|"
             r"what (?:day|date) is (?:it|today)(?: today)?|what day of the week is it(?: today)?|"
             r"what is the day(?: today)?",
             r"\b(?:(?:what|which|the) day|the date)\b", "The user is asking what day it is today."),
    "battery": (rf"{TELL}(?:the |my |your )?battery(?: level| status| life| percentage| at| left)*|"
                r"how much (?:battery|charge) (?:is|do i have|have i got|have we got)(?: left)?|"
                rf"how is (?:the |my )?battery(?: doing)?|is (?:it|{COMPUTER}) (?:charging|plugged in)",
                r"\b(?:battery|charging|plugged in)\b", "The user is asking about the battery of this computer."),
    "memory": (rf"{TELL}(?:the |my )?(?:ram|memory)(?: usage| use)|"
               r"how much (?:free |spare )?(?:ram|memory) (?:is|do i have|have i got|are you|am i|is being)"
               r"(?: free| left| available| used| using| in use)?",
               r"\b(?:ram|memory)\b", "The user is asking how much memory is free on this computer."),
    "processor": (rf"{TELL}(?:the |my )?(?:cpu|processor)(?: usage| use| load)|"
                  r"how (?:busy|loaded) is (?:the |my )?(?:cpu|processor)",
                  r"\b(?:cpu|processor)\b", "The user is asking how busy the processor is."),
    "graphics": (rf"{TELL}(?:the |my )?(?:gpu|vram|graphics(?: card)?)(?: memory)?(?: usage| use)|"
                 r"how much (?:free )?(?:vram|(?:gpu|graphics) memory) (?:is|do i have)"
                 r"(?: free| left| available| used| in use)?",
                 r"\b(?:gpu|vram|graphics)\b", "The user is asking how much graphics memory is used."),
    "computer": (rf"{TELL}{COMPUTER} (?:status|stats)|how is {COMPUTER} doing|status report", None, ""),
    "model": (r"(?:what|which) (?:(?:ai|language) )?model (?:are you (?:running|using)|is (?:running|loaded))|"
              r"is (?:the|your) (?:ai |language )?model (?:running|loaded|ready)", None, ""),
    "desktop": (r"(?:show|go to|take me to)(?: me)? (?:the |my )?desktop|minimi[sz]e (?:everything|all(?: the)? windows)",
                None, ""),
    "minimize": (rf"minimi[sz]e(?: {WINDOW})?",
                 r"\b(?:minimi[sz]e|shrink|hide|out of (?:the|my) way)\b", "The user wants to minimize this window."),
    "maximize": (rf"maximi[sz]e(?: {WINDOW})?|make {WINDOW} (?:full ?screen|full size)",
                 r"\b(?:maximi[sz]e|bigger|full ?screen|full size)\b", "The user wants to maximize this window."),
    "restore": (rf"restore(?: {WINDOW})?", None, ""),
}
QUESTIONS = {name: (re.compile(whole), cue and re.compile(cue), check)
             for name, (whole, cue, check) in QUESTIONS.items()}
CHANGES_WINDOWS = {"desktop", "minimize", "maximize", "restore"}
# Words that add nothing to a request in other words. Any word outside this and the cue leaves it to the model.
PLAIN = frozenset("are current currently do have i in is it me my now of on please still tell the this today we week "
                  "what which you your".split())
# "A" and "any" are left out: "what is a GPU" asks about GPUs, not about this computer.
COMPUTER_WORDS = PLAIN | frozenset(
    "am at being check computer doing free full get getting got hard how laptop left level looking low machine make much "
    "out pc percent running show usage use used using window windows working".split())
# Questions about a thing, and requests not to do it, contain the same words as the request itself.
OTHER_MEANING = re.compile(r"^(?:how (?:do|does|can|should|would|to)|why|when|where|who|if|should|explain|"
                           r"(?:what|which) (?:cpu|processor|gpu|graphics|ram|memory))\b"
                           r"|\b(?:not|don t|do not|never|without|instead|need)\b")
OPEN = re.compile(r"(?:open|launch|start|run|fire up|load|open up|start up|pull up) (?:up )?(?P<rest>.+)")
SWITCH = re.compile(r"(?:switch(?: over)?(?: back)? to|go(?: back)? to|bring up|focus(?: on)?|show me|jump to) "
                    r"(?P<rest>.+)")
CHANGE = re.compile(r"(?P<action>minimi[sz]e|maximi[sz]e|restore) (?P<rest>.+)")
APP = re.compile(r"(?:the |my )?(?P<name>.+?)(?: (?:app|application|program|window))?")


def plain(text):
    """Lower case words without politeness, so that one pattern covers the ways people ask."""
    value = re.sub(r"\b(what|it|that|how|where|who)['’]s\b", r"\1 is", text.casefold())
    value = " ".join(re.findall(r"[^\W_]+", value))
    while (cut := TAIL.sub("", LEAD.sub("", value + " ").strip())) != value:
        value = cut
    return value


def spoken_time(now):
    return f"It’s {now.hour % 12 or 12}:{now.minute:02d} {'AM' if now.hour < 12 else 'PM'}."


def gigabytes(mib):
    return f"{mib / 1024:.1f}".removesuffix(".0")


def battery():
    class PowerStatus(ct.Structure):
        _fields_ = [("plugged", ct.c_ubyte), ("flag", ct.c_ubyte), ("percent", ct.c_ubyte), ("saver", ct.c_ubyte),
                    ("seconds", w.DWORD), ("full_seconds", w.DWORD)]

    status = PowerStatus()
    if not ct.WinDLL("kernel32").GetSystemPowerStatus(ct.byref(status)):
        return "Windows did not report the battery."
    if status.flag & 128 or status.percent > 100:
        return "This computer has no battery."
    state = "charging" if status.flag & 8 else "plugged in" if status.plugged == 1 else "not plugged in"
    return f"The battery is at {status.percent} percent and {state}."


def memory():
    total, free, _ = probe_system_ram()
    return (f"{gigabytes(free)} of {gigabytes(total)} gigabytes of memory are free." if total
            else "Windows did not report its memory.")


def processor(seconds=0.25):
    def times():
        idle, kernel, user = (w.FILETIME() for _ in range(3))
        ct.WinDLL("kernel32").GetSystemTimes(ct.byref(idle), ct.byref(kernel), ct.byref(user))
        idle, kernel, user = (value.dwHighDateTime << 32 | value.dwLowDateTime for value in (idle, kernel, user))
        return idle, kernel + user  # Kernel time includes idle time.

    before = times()
    sleep(seconds)
    idle, total = (after - start for after, start in zip(times(), before))
    return f"The processor is at {round(100 * (1 - idle / total)) if total else 0} percent."


def graphics():
    cards = gpu_snapshot()
    if not cards:
        return "I can’t read the graphics memory on this computer."
    return " ".join(f"{gigabytes(card['used_mib'])} of {gigabytes(card['total_mib'])} gigabytes of graphics memory "
                    "are in use." for card in cards.values())


class Refused(Exception):
    """A command that must not run. The message is the spoken reply."""


class VoiceCommands:
    def __init__(self, turns, *, windows=None, now=datetime.now):
        self.turns = turns
        self.windows = windows or WindowControl()
        self.now = now

    def _classifier(self):
        classifier = self.turns._active_system_one()
        return classifier if classifier is not None and classifier.active and classifier.gates.command_check else None

    def prepare(self):
        """Load System One and the app list in the background. Each takes most of a second."""
        def load():
            if (classifier := self._classifier()) is not None:
                classifier.warm()
            self.windows.refresh()

        Thread(target=load, name="jarvis-command-prepare", daemon=True).start()

    @staticmethod
    def is_stop(text):
        return bool(STOP.fullmatch(plain(text)))

    def match(self, text):
        """Return (command, app name or None), or None when the model should answer."""
        request = plain(text)
        if not request or len(request.split()) > MAX_WORDS:
            return None
        for name, (whole, _, _) in QUESTIONS.items():
            if whole.fullmatch(request):
                return name, None
        for name, pattern in (("open", OPEN), ("switch", SWITCH), ("change", CHANGE)):
            if found := pattern.fullmatch(request):
                action = name if name != "change" else found["action"].replace("ise", "ize")
                return action, APP.fullmatch(found["rest"])["name"]
        return self._confirmed(text, request)

    def _confirmed(self, text, request):
        if OTHER_MEANING.search(request):
            return None
        near = [(name, check) for name, (_, cue, check) in QUESTIONS.items()
                if cue and cue.search(request) and not set(cue.sub(" ", request).split())
                - (PLAIN if name in ("time", "date") else COMPUTER_WORDS)]
        classifier = self._classifier() if len(near) == 1 else None
        if classifier is None:
            return None
        name, check = near[0]
        answer = classifier.evaluate_noul(f"The user told their computer: {text.strip().rstrip('.?!')}.", check,
                                          threshold=CONFIRM, gate="voice_command")
        return (name, None) if answer.verdict and not answer.fallback else None

    def run(self, task_id, text, *, approve=None):
        """Do what a simple request asks and return the reply, or None when the model should answer.

        approve is given the action in words and returns whether the user allowed it on screen. Leave it out only
        when the user pressed a button to speak.
        """
        found = self.match(text)
        if found is None:
            return None

        def allow(action):
            self._refuse_in_plan_mode(task_id)
            if approve is not None:
                if not approve(action):
                    raise Refused("I didn’t do that, because it wasn’t approved in the Jarvis window.")
                self._refuse_in_plan_mode(task_id)  # It may have been turned on during the wait.

        try:
            reply = self._do(*found, allow)
        except Refused as exc:
            reply = str(exc)
        except (OSError, JarvisError, ToolError):
            reply = "Windows didn’t let me do that."
        if reply is not None:
            self._save(task_id, text, reply)
        return reply

    def _refuse_in_plan_mode(self, task_id):
        if self.turns.state.plan_mode(task_id):
            raise Refused("Plan mode is on, so I can’t open apps or change windows in this chat.")

    def _save(self, task_id, text, reply):
        """Keep the exchange in the conversation, like any other spoken turn."""
        try:
            task, _, _, generation = self.turns.state.snapshot(task_id, 0)
            self.turns.state.save_turn(task, generation, text, reply)
        except JarvisError:
            pass  # The conversation changed meanwhile. The reply is still true.

    def _do(self, command, app, allow):
        """allow raises Refused unless the action it is given may run. Everything that changes something calls it."""
        if app is not None:
            return self._app(command, app, allow)
        if command in CHANGES_WINDOWS:
            return self._window(command, allow)
        now = self.now()
        return {
            "time": lambda: spoken_time(now),
            "date": lambda: f"It’s {now:%A}, {now:%B} {now.day}.",
            "battery": battery, "memory": memory, "processor": processor, "graphics": graphics,
            "computer": lambda: " ".join((processor(), memory(), graphics())),
            "model": self._model,
        }[command]()

    def _model(self):
        try:
            self.turns.runtime.health()
        except JarvisError:
            return "The language model isn’t running."
        profile = self.turns.active_model_profile
        return f"{getattr(profile, 'name', None) or 'The language model'} is running."

    def _window(self, command, allow):
        if command == "desktop":
            allow("Show the desktop")
            return "Here’s the desktop." if self.windows.show_desktop() else "Windows didn’t let me do that."
        handle = self.windows.active()  # Found before asking: answering puts the Jarvis window in front.
        if handle is None:
            return "No other app’s window is in front."
        allow(f"{command.capitalize()} the window in front")
        done = self.windows.show(handle, command)
        return f"{command.capitalize()}d the window." if done else "Windows didn’t let me do that."

    def _app(self, command, spoken, allow):
        """Act on an app by name. A name that fits no app was not a request for one, so the model answers."""
        if command != "open" and (handle := self.windows.find_window(spoken)) is not None:
            allow(f"{'Switch to' if command == 'switch' else command.capitalize()} {spoken.title()}")
            done = (self.windows.switch(handle) if command == "switch" else self.windows.show(handle, command))
            verb = "Switched to" if command == "switch" else f"{command.capitalize()}d"
            return f"{verb} {spoken.title()}." if done else f"Windows didn’t let me do that with {spoken.title()}."
        app = self.windows.find_app(spoken)
        if app is None:
            return None
        if command != "open":
            return f"{app[0]} isn’t open."
        allow(f"Open {app[0]}")
        self.windows.open_app(app[1])
        return f"Opening {app[0]}."
