# Security & Privacy Policy

## Local-First Execution
All production inference for Jarvis must run on local hardware without sending private documents, clipboard text, or credentials to external APIs.
External web search is permitted only for standalone public queries after private-term filtering.

## Credential Handling
API keys, session tokens, and passwords must never be written into SQLite turn history or exported draft artifacts.
Rotate any locally stored service key every 90 days and verify `.env` files remain excluded from version control.

## Audit Logging
Every tool execution receipt must record the tool name, target path, and outcome status in redacted form.
Unverified external content must remain isolated from system instructions using untrusted-data boundaries.
