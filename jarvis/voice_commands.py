"""Answer simple spoken requests from Python, without the language model.

A request runs here only when all of it matches a known phrase. Everything else goes to the model, so a miss costs
time, not a wrong action.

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

LEAD = re.compile(r"^(?:hey|hi|ok|okay|um|uh|so|and|now|just|please|jarvis|(?:can|could|would|will) you(?: please)?|"
                  r"go ahead and|(?:i want|i would like) you to)\s+")
TAIL = re.compile(r"\s+(?:please|for me|right now|now|thanks|thank you|jarvis)$")
STOP = re.compile(r"(?:(?:stop|cancel)(?: (?:it|that|talking|speaking|please))*|(?:be )?quiet|hush|shush|shut up|"
                  r"never ?mind|(?:that is |that will be )?enough|that is all)")
TELL = r"(?:(?:tell|give) me |do you know |what is |what are |check |show me )?"
COMPUTER = r"(?:(?:my|the|this|your) )?(?:computer|pc|laptop|machine|system)"
WINDOW = r"(?:it|this|that|(?:this|that|the|my|the current|the active) (?:window|app))"
SOME_WINDOW = r"(?:this|that|the|my|the current|the active) (?:window|app)"

# How people ask about a part of the computer without naming a reading: "is my battery low", "am I out of memory".
HOW = r"(?: (?:still|getting|running|being|really|very|almost|nearly))*"
LEVEL = (r"(?:low|empty|busy|high|(?:at )?full|used(?: much)?|working(?: very| really)? hard|charging|charged|"
         r"plugged in|maxed out)")


def state_of(part):
    return (rf"|is (?:my|the|this|your) {part}{HOW} {LEVEL}|how is (?:my|the|your) {part} (?:looking|doing)"
            rf"|how (?:hard|busy|full|low|high|charged) is (?:my|the|your) {part}(?: working| running)?"
            rf"|(?:am i|are we|is it|is {COMPUTER}){HOW} (?:low on|out of|short on|using(?: much| a lot of)?) "
            rf"(?:the |my )?{part}|how much {part} (?:am i|are we|is {COMPUTER}) using")


# name: whole requests
QUESTIONS = {
    "time": (rf"(?:do you know )?what time (?:is it|it is)|{TELL}(?:the )?(?:current )?time(?: is it| it is)?|"
             r"(?:have you )?got the time"
             r"|what time (?:do|have) (?:you|we) (?:have|got)|do you have the time"),
    "date": (rf"{TELL}(?:the |today s )?(?:current )?date(?: is it| it is)?(?: today)?|what is today|"
             r"what (?:day|date) is (?:it|today)(?: today)?|what day of the week is it(?: today)?|"
             r"what is the day(?: today)?"
             r"|what day do we have(?: today)?|(?:what is )?the day of the week"),
    "battery": (rf"{TELL}(?:the |my |your )?battery(?: level| status| life| percentage| at| left)*|"
                r"how much (?:battery|charge) (?:is|do i have|have i got|have we got)(?: left)?|"
                rf"how is (?:the |my )?battery(?: doing)?|is (?:it|{COMPUTER}) (?:charging|plugged in)" + state_of("battery")),
    "memory": (rf"{TELL}(?:the |my )?(?:ram|memory)(?: usage| use)|"
               r"how much (?:free |spare )?(?:ram|memory) (?:is|do i have|have i got|are you|am i|is being)"
               r"(?: free| left| available| used| using| in use)?" + state_of("(?:ram|memory)")),
    "processor": (rf"{TELL}(?:the |my )?(?:cpu|processor)(?: usage| use| load)|"
                  r"how (?:busy|loaded) is (?:the |my )?(?:cpu|processor)" + state_of("(?:cpu|processor)")),
    "graphics": (rf"{TELL}(?:the |my )?(?:gpu|vram|graphics(?: card)?)(?: memory)?(?: usage| use)|"
                 r"how much (?:free )?(?:vram|(?:gpu|graphics) memory) (?:is|do i have)"
                 r"(?: free| left| available| used| in use)?" + state_of("(?:gpu|vram|graphics(?: card| memory)?)")),
    "computer": (rf"{TELL}{COMPUTER} (?:status|stats)|how is {COMPUTER} doing|status report"),
    "model": (r"(?:what|which) (?:(?:ai|language) )?model (?:are you (?:running|using)|is (?:running|loaded))|"
              r"is (?:the|your) (?:ai |language )?model (?:running|loaded|ready)"),
    "desktop": (r"(?:show|go to|take me to)(?: me)? (?:the |my )?desktop|minimi[sz]e (?:everything|all(?: the)? windows)"),
    "minimize": (rf"minimi[sz]e(?: {WINDOW})?"
                 rf"|(?:hide|shrink) {SOME_WINDOW}|(?:get|move) {SOME_WINDOW} out of (?:the|my) way"),
    "maximize": (rf"maximi[sz]e(?: {WINDOW})?|make {WINDOW} (?:full ?screen|full size)"
                 rf"|(?:enlarge|expand) {SOME_WINDOW}|make {SOME_WINDOW} bigger"),
    "restore": (rf"restore(?: {WINDOW})?"),
}
QUESTIONS = {name: re.compile(whole) for name, whole in QUESTIONS.items()}
CHANGES_WINDOWS = {"desktop", "minimize", "maximize", "restore"}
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

    def prepare(self):
        """Load the app list in the background. It takes most of a second."""
        Thread(target=self.windows.refresh, name="jarvis-command-prepare", daemon=True).start()

    @staticmethod
    def is_stop(text):
        return bool(STOP.fullmatch(plain(text)))

    def match(self, text):
        """Return (command, app name or None), or None when the model should answer."""
        request = plain(text)
        if not request or len(request.split()) > MAX_WORDS:
            return None
        for name, whole in QUESTIONS.items():
            if whole.fullmatch(request):
                return name, None
        for name, pattern in (("open", OPEN), ("switch", SWITCH), ("change", CHANGE)):
            if found := pattern.fullmatch(request):
                action = name if name != "change" else found["action"].replace("ise", "ize")
                return action, APP.fullmatch(found["rest"])["name"]
        return None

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
        lock = self.turns.chat_lock(task_id)

        def save():
            try:
                task, _, _, generation = self.turns.state.snapshot(task_id, 0)
                self.turns.state.save_turn(task, generation, text, reply)
            except JarvisError:
                pass  # The conversation changed meanwhile. The reply is still true.

        def save_after():
            with lock:
                save()

        if lock.acquire(blocking=False):
            try:
                save()
            finally:
                lock.release()
        else:
            # Saving now would make the running turn lose its reply, and waiting would delay this one.
            Thread(target=save_after, name="jarvis-command-save", daemon=True).start()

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
