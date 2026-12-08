# Incident Retrospective — 2026-11-18

## Root Cause
During a 12-turn workspace debugging session, unbudgeted tool outputs exceeded the 4,096-token context window and dropped the user's earliest constraint ("never modify production migrations") before the final patch turn.

## Impact
Two local test runs failed with HTTP 400 context-overflow errors from llama-server, and one generated draft omitted the required `deployment-runbook.md` citation.

## Action Items
1. Enforce deterministic per-bucket token budgeting in `jarvis/context_budget.py` with reserved output tokens.
2. Preserve unresolved constraints, user preferences, and source citations whenever any bucket overflows.
3. Add a held-out evaluation suite to verify retention before shipping any routing or compression changes.
