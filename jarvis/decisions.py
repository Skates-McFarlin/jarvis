"""Small decisions the main model makes about a request: think longer, read the user's documents, or flag a conflict.

Each decision is one multiple-choice question. Only the probabilities of the option letters are read, so it takes one
token. The running model answers, which needs no extra memory, and the server keeps the conversation it has cached.

A decision is None when the model cannot give one: the server is stopped, busy or slow, the backend does not report
probabilities, or the reply is not one of the options. Callers then keep to their own rules.
"""

from .config import JarvisError
from .runtime import turn_time_limit


TIME_LIMIT = 5.0  # Seconds. A decision that takes longer is dropped, so it cannot hold up a reply for long.
MAX_CHARS = 3000
MIN_OPTION_SHARE = 0.5  # The options together must be at least this likely as the reply.

# Least probability needed to act. Chosen on the calibration examples in tests/evals/decisions_eval.py.
DEEP = 0.95
DOCUMENTS = 0.98
CONFLICT = 0.95


def clip(text):
    text = text.strip()
    return text if len(text) <= MAX_CHARS else f"{text[:MAX_CHARS * 2 // 3]}\n[...]\n{text[-MAX_CHARS // 3:]}"


class Decisions:
    def __init__(self, runtime, *, cancel=None):
        self.runtime, self.cancel = runtime, cancel

    @classmethod
    def of(cls, config, setting, runtime, *, cancel=None):
        """Decisions for this runtime, or None when *setting* under [decisions] is false or nothing can answer."""
        if not getattr(config, "decisions", {}).get(setting, True) or not hasattr(runtime, "choose"):
            return None
        return cls(runtime, cancel=cancel)

    def deep(self, text):
        """How likely the request needs long thinking."""
        return self._ask("User's message: " + clip(text), "Select exactly one option.",
                         "How much should an AI assistant think before it answers this message?", (
            "none - No long thinking: small talk, a simple fact, a short piece of writing or an everyday question.",
            "deep - Deep thinking: a hard problem with several steps, such as logic, calculation, comparison or "
            "careful analysis."))

    def documents(self, text):
        """How likely the answer is in the user's own documents."""
        return self._ask("User's message: " + clip(text), "Decide whether the statement is true.",
                         "Answering this needs the user's own saved documents.", (
            "false - general knowledge, conversation or creative writing is enough",
            "true - it asks about the contents of the user's or their organisation's own files, notes, policies or "
            "reports"))

    def conflict(self, saved, new):
        """How likely two facts cannot both be true."""
        return self._ask(f"Saved fact: {saved}\nNew fact: {new}",
                         "Decide whether the statement is true.", "The new fact contradicts the saved fact.", (
            "false - both can be true at the same time", "true - both cannot be true at the same time"))

    def _ask(self, state, task, question, options):
        """Probability of the second of two options, or None."""
        if self.cancel is not None and self.cancel.is_set():
            return None
        prompt = (f"{state}\n\n{task}\n{question}\nA. {options[0]}\nB. {options[1]}\n\nReply with the letter only.")
        try:
            with turn_time_limit(TIME_LIMIT):
                shares = self.runtime.choose(prompt, "AB", cancel=self.cancel) or {}
        except (JarvisError, OSError):
            return None
        a = max(0.0, float(shares.get("A", 0.0)))
        b = max(0.0, float(shares.get("B", 0.0)))
        total = a + b
        return b / total if total >= MIN_OPTION_SHARE else None
