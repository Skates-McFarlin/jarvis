# Developer Onboarding Guide

## Environment Setup
Install Python 3.11 and create a virtual environment in `.venv` using `requirements.txt`.
On Windows, verify `py -3.11 -X utf8 -m unittest discover -s tests` passes before opening a pull request.

## Branching & Code Review
Keep UI styling changes separate from routing and context-budgeting benchmarks.
Every PR touching `jarvis/routing.py` or `jarvis/context_budget.py` must attach reproducible JSON benchmark output from the held-out suite.

## Voice & Screen Dependencies
Voice dependencies live in `requirements-voice.txt` and wake-word dependencies live in `requirements-wake.txt`.
Do not require microphone hardware for headless unit tests.
