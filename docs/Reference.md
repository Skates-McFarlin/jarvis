# Jarvis reference

Detailed behaviour, configuration and command line use. Start with the [README](../README.md) to install Jarvis.

Run the commands from the Jarvis folder. After using the installer, replace `py -3.11` with `.\.venv\Scripts\python.exe`.

## Try it without a model

Run these commands from the Jarvis folder in PowerShell. The tool layer uses pinned Pydantic dependencies. The recorded inference baseline used CPython 3.11.0 and SQLite 3.38.4.

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m jarvis roles
py -3.11 -X utf8 -m unittest discover -s tests -v
py -3.11 -X utf8 -m tests.baseline --out .jarvis/fixture.jsonl --demo-out .jarvis/demo.txt
```

Use fresh output paths for a repeat of the synthetic run. The command starts a local HTTP fixture and calls the normal CLI for `probe`, `demo` and `bench` against both protocols. The resulting JSONL labels every row `synthetic_http_fixture`.

## Use the local CLI

Start a resident server in its own PowerShell terminal. This example uses Q4_K_M. For the smaller profile, substitute the IQ4_XS file.

```powershell
$jarvisServer = Join-Path $env:LOCALAPPDATA 'JarvisRuntime\b12977\llama-server.exe'
$jarvisModel = Join-Path $env:USERPROFILE 'JarvisModels\Qwen3.5-9B-Q4_K_M.gguf'
& $jarvisServer --model $jarvisModel --alias jarvis --host 127.0.0.1 --port 8080 --ctx-size 4096 --parallel 1 --n-gpu-layers 99 --device CUDA0 --jinja --no-mmproj --no-context-shift --cache-type-k f16 --cache-type-v f16 --flash-attn auto --reasoning-format deepseek --no-webui
```

A server you start this way has no key, so web pages and other programs on your computer can use it while it runs. Servers that Jarvis starts, including `vision-serve`, require a new random key for each launch. The key is saved encrypted for your Windows account in the state directory, so the window and `jarvis exec` can share a server when they use the same state directory.

Before each prompt, Jarvis checks that the program on the port reports a model alias, as llama.cpp does. If it does not, nothing is sent. To use a compatible server that reports none, set `allow_unidentified_server = true` under `[llama]`. Jarvis then sends prompts to whatever program answers on that port. This check catches an unrelated program by accident, not one that pretends to be a model server.

Then open another PowerShell terminal in this folder. Replace `1` with the task ID returned by `task start`.

```powershell
py -3.11 -m jarvis probe
py -3.11 -m jarvis demo
py -3.11 -m jarvis task start "Record the pilot opening date" --role '@admin'
py -3.11 -m jarvis task update 1 --file fixtures/objective-state.json
py -3.11 -m jarvis ask 1 --mode fast --text "What opening date is recorded?"
py -3.11 -m jarvis ask 1 --mode thinking --text "If opening moves one week later, what would the date be?"
py -3.11 -m jarvis task complete 1
py -3.11 -m jarvis sprint
```

Use `Ctrl+C` during `ask` to close the HTTP stream and leave the objective open. A canceled, truncated or failed turn leaves no usable history entry. If a clarification is outstanding, use `task update ID --status waiting` and record `pending_questions` in a JSON patch. Follow up on the same task, then set it back to `active`. Only `task complete ID` counts an objective. `task cancel ID` closes an objective without consuming a sprint completion. Terminal tasks are read-only. Create a follow-on objective with `task start ... --from-task ID` to bring forward a completed objective's explicit state.

The third completion commits the task and increments the project’s context generation atomically. Open objectives keep their explicit record and use history only from the new generation. A new objective with a linked source gets that source’s explicit record. Ordinary history stores only user and final texts. Task JSON patches accept `facts`, `constraints`, `artifacts` and `pending_questions` as string arrays and `pending_action` as a string or null. Jarvis treats these fields as context and displays them in `task show`. It bounds history by recent turn pairs and prompt bytes. When the history is full, Jarvis drops the oldest half of `max_history_pairs` at once, so the start of the prompt stays the same for several turns and the server can reuse its processed prompt. The explicit record goes in a short note just before the current message. The byte ceiling is a local guard, and the server applies the actual token limit. `timeout_seconds` under `[local]` bounds the model time of a whole turn, so a tool proposal, its answer and any retry share it. Waiting for your approval does not count, and [writing emails](#list-steps) for a list has its own limit. Every prompt leaves a quarter of the context for the reply. A thinking reply may also use whatever room the prompt leaves, up to the model's `thinking_max_tokens`.

Copy `jarvis.toml` to `jarvis.local.toml` for project-local tweaks. Change `local.project` for an independent sprint. Relative state and fixture paths are relative to the configuration file. The default SQLite database and server logs are under `.jarvis/`. Any `--config` or `--backend` selector goes before the subcommand.

## Code mode

Press **Code** under the message box to have the coding agent answer in the chat. The strip above the message box shows its controls:

| Control | What it does |
| --- | --- |
| Folder | Chooses the project folder. The agent works only inside it. |
| **Plan**, **Ask**, **Auto-edit** | Plan only reads. Ask waits for your approval before each edit and each command, except commands that only read. Auto-edit applies edits at once and still asks before commands that can change something. |
| Chrome | Shows whether the Chrome extension is connected. |
| **Undo** | Puts back the file from before the latest edit. |
| **New session** | Starts an empty chat with a fresh agent. Files already written are kept. |

While a message runs, the line above the message box shows the step, what it is doing and for how long, such as "Step 3/24 · Running pytest -q · 12 s". Press Esc in the message box to stop it.

Each reply lists its steps, such as "Read app.py" and "Ran pytest -q". The list folds into one line when the reply is done. It is not saved, so a chat you open again shows only the messages.

An approval card shows the diff or the command. **Always Allow (Session)** also approves later actions of the same kind, and the card names what that covers. A command is covered by its program, such as every `npm` command. A command with parentheses or several lines is covered only in its exact form, because it could run a second command. A shell such as `powershell`, or a program given by path, is covered only in its exact form too. These rules end with the coding session.

In Chrome, a rule covers one site. A click on a button that can buy, send, delete or confirm something asks every time, and so does a button without a name or a field for a password or card. Jarvis reads a page on this computer without asking, but asks before it reads a tab of another site. Its list of tabs shows only the site name for those.

Once the agent has read your files, command output or screen, it asks before a web search, and before its own browser opens an address that you did not write in your message, because either could carry what it read.

**Type errors and undefined names.** After each edit of a Python file, the agent is told about names that do not exist and similar mistakes that the edit added. If the project sets up `mypy`, `pyright` or TypeScript and has it installed, that checker also runs before the first edit and after the last one of a message. Only errors the edits added count, and the agent has to fix them. A checker that needs more than 90 seconds or cannot start is listed as skipped.

**Long command output.** The agent sees the start and the end of a command's output, and can look up any other line or search all of it. The latest 20 long outputs are kept in memory until the session ends.

**Task list.** For work with several changes the agent keeps a list, and its steps show the progress, such as "2 of 5 done". If it stops with open tasks, Jarvis sends it back once. The list is saved with the session.

When the project's checks fail or cannot run after an edit, Jarvis adds "Not verified" and the reason to the reply, whatever the model wrote.

**Long files and sessions.** One step can write about 600 lines, and the agent writes a longer file in parts. A call that is cut off at that limit writes nothing, and the agent is told to split it. When a session fills most of the model's context, Jarvis shortens old tool results. If that is not enough, the model summarises the older part. Your recent messages from that part and the names of the changed files are kept word for word, and the agent reads a file again before it edits it.

A message ends early with "Stopped" and the reason when it reaches 24 steps, or when the model gives five replies in a row that cannot be used. Edits made until then stay, and the reply says whether they passed the checks.

**Artifacts** lists every file changed in the session with its full diff. **Coding agent**, also on the right, shows:

- the Chrome connection, with a button that copies the pairing token. The connection needs `enabled = true` under `[bridge]`.
- the MCP servers. **Connect and list tools** starts them and lists what they offer.
- background processes, such as a development server, with **Stop**.
- what is always allowed, to remove one by one or all at once.
- saved sessions. **Resume here** continues one with your next message, including one started with `jarvis agent` in a terminal. **Copy terminal command** continues it there instead.

Ctrl+K has the same commands: turn Code mode on or off, choose the folder, switch the permission mode, undo, compact the context and resume the last session.

### Slash commands

Type `/` in the message box for a menu. The arrow keys move in it, Enter or Tab runs the command and Esc closes it. The commands match those of `jarvis agent`:

| Command | What it does |
| --- | --- |
| `/plan`, `/ask`, `/auto` | Switch the permission mode. `/auto` also turns Code mode on. With Code mode off, `/plan` and `/ask` turn [plan mode](#plan-mode) on and off. |
| `/diff`, `/undo` | Open everything the session changed, or undo the latest edit |
| `/compact`, `/reset` | Shorten earlier tool results, or start an empty chat with a fresh agent |
| `/sessions`, `/resume` | List saved sessions, or continue the latest one. `/resume ID` continues another. |
| `/rules`, `/rules clear` | List or remove what is always allowed |
| `/mcp`, `/chrome` | Open the **Coding agent** panel |
| `/code` | Turn Code mode on or off |

Any other text goes to the model, also when it starts with one of these words, such as "/plan a trip". Outside Code mode the menu lists your [skills](#skills) too, and a skill with the same name as a command replaces it.

### Console errors from Chrome

When the open tab is a page on `localhost` or `127.0.0.1` that has logged errors, the Jarvis side panel in Chrome shows how many. Click the count to send them to the window. Code mode opens with a drafted message and the errors attached, and nothing runs until you send it. The model gets the errors as untrusted data, because the page wrote them. This needs the window open and Chrome paired. After an update, reload the extension in `chrome://extensions`, and then the page.

## Review changes to a local project

This review runs in a terminal with a local text model running. If it is interrupted, you can [resume it](#resume-a-run) in the window, where its diff opens in the [Artifacts pane](#the-artifacts-pane). Jarvis reads small source ranges, shows the proposed diff and project checks, and asks before it changes anything. The result lists files changed, the applied diff, and check exit codes. A stopped run or a failed check retains edits already written and records them on the task.
Jarvis also requires the [project's own tests and linter](#checks-before-work-is-complete) to pass.

```powershell
py -3.11 -X utf8 -m jarvis workspace 'C:\Projects\sample' 'Fix the mismatch between the config and the UI'
```

After approval, Jarvis runs only common test, lint and build commands from programs installed on your PATH, such as `pytest -q` or `npm run lint`. These run your project's own code. Anything else is listed as a manual check for you to run, including inline code, package downloads and programs given by path.

While it investigates, the planner can also run one check at a time with `workspace_check`, for example to see a failing test before it proposes a fix. **This runs your project's own code before you approve anything**, on the files as they are in the selected folder. It takes only a command that could run after approval, or one of the project's required checks (from [`[hooks.code]`](#checks-before-work-is-complete) or the project's files), so inline code such as `python -c` and other programs given by path are refused before they start. A check stops after 60 seconds, and it counts as one of the run's inspection steps and against its time limit. The planner sees the exit code and the end of the output, with pytest's short test summary kept whole. **Stop** ends the check's process and anything it started. [Plan mode](#plan-mode) refuses it.

The workspace tools read UTF-8 source inside the selected local folder. The planner lists a folder (up to 150 entries, with a count of any left out), finds files by a glob such as `**/test_*.py`, searches text and reads short line ranges. A search ignores case and takes a literal string or, with `regex`, a Python regular expression matched line by line, stopped after one second on any one file. An optional glob limits which files are searched, and it returns 9 matches unless asked for up to 30. Searches walk the folder level by level in name order and cover up to 6,000 files or 64 MiB, enough for a project of a few thousand source files. A search that stops early names the folders it did not reach. Hidden, dependency and credential paths, such as `.venv`, `node_modules` and `.env` files, and linked files and folders stay out of reach. Git inspection supports a standalone checkout selected at its root. Approvals apply to existing files and exact replacements. A proposal is sized so that it fits in what the model context leaves after the prompt. At 16,384 and 24,576 tokens it holds up to 6 replacements of 500 characters before and after and 1 new file of 1,500 characters. Smaller contexts allow less. 32,768 tokens allow 6 replacements of 1,000 characters and 2 new files of 3,000 characters, and 49,152 tokens or more allow 8 replacements of 1,800 characters and 4 new files of 6,000 characters. A larger change is proposed in parts. Each step's prompt keeps as many recent tool results as the context holds after room for the largest proposal. Jarvis counts the prompt as the model server counted the previous one, so a 24,576-token context keeps about 45 KB of results. Results that do not fit are named in a short notice, with their paths and line ranges, so the planner can read them again. The planner may also keep working notes of up to 600 characters with each step. Jarvis sends the latest notes with every later step, including after new directions from you, and treats them as data, not instructions. Jarvis compares the current file bytes with the inspected version before editing. Close an editor's exclusive lock and inspect again if an approved file is busy. The built-in Python source check validates syntax and named imports from local modules using a bounded source snapshot. Project-specific commands such as `pytest` are shown for manual execution when Jarvis cannot enforce their scope.

Optional `[workspace]` settings in `jarvis.toml` override the planner's investigation limits and mode:

```toml
[workspace]
steps = 18       # default: 10 (<8,192 ctx), 15 (8,192+), or 18 (16,384+)
seconds = 240    # default: 150 (<8,192 ctx), 200 (8,192+), or 240 (16,384+)
mode = "fast"    # "fast" (default, temperature 0) or "thinking"
```

When `mode = "thinking"`, the planner uses the `[modes.thinking]` sampling settings, counts thinking tokens against the step's reply budget (at most the room the prompt leaves in context), and keeps thinking text out of the saved workspace history.

The release replay runs selected tests across the main workflows. The timing command uses the same workspace agent on a disposable two-file fixture. `python -m tests.evals.coding_agent_eval --mode live` gives the Code mode agent 11 small tasks in temporary folders and checks each result by running it. Add `--live` when the configured local model server is running to measure real inference, and `--mode fast` or `--mode thinking` to override `[workspace] mode` for a run.

```powershell
py -3.11 -X utf8 -m tests.workflow_regression --out .jarvis/release.json
py -3.11 -X utf8 -m tests.workspace_timing --repeats 3 --out .jarvis/workspace-fixture.jsonl
py -3.11 -X utf8 -m tests.workspace_timing --live --repeats 3 --out .jarvis/workspace-live.jsonl
```

## Use scoped tools

Start an objective and use its returned ID. Explicit tools work with the model server stopped. Pass JSON in a UTF-8 file in Windows PowerShell to preserve quotes.

```powershell
py -3.11 -m jarvis task start "Review the pilot and draft a note"
'{"path":"pilot-notes.md"}' | Set-Content -Encoding utf8 .jarvis/read-args.json
py -3.11 -m jarvis ask 1 --tool file_read --arguments-file .jarvis/read-args.json
'{"name":"pilot-draft.md","content":"The pilot opens on January 14."}' | Set-Content -Encoding utf8 .jarvis/draft-args.json
py -3.11 -m jarvis ask 1 --tool draft_create --arguments-file .jarvis/draft-args.json --intent-id pilot-draft-v1
py -3.11 -m jarvis tool-events 1
```

With a compatible model running, try `ask 1 --text "Read pilot-notes.md and tell me the opening date"`. The default uses one typed JSON envelope. Use `--tool-mode native` to test streamed llama.cpp function calls with a compatible template, or `--tool-mode off` for a text-only turn. The router uses only your current request and shortlists at most three role-allowed tools. When it finds multiple operations or filenames, specify one of each. Put the action in the first line, or in a short closing paragraph of its own after a blank line, so drafted or pasted text never triggers a tool. A closing paragraph is ignored when the first line introduces pasted material (it ends with a colon or asks Jarvis to write, reply to or proofread something). Include a relative filename for a local file action. Quote filenames with spaces.

If a tool proposal has a small slip, Jarvis repairs it once in code, without asking the model again, and checks the result against the same strict schema. It repairs a code fence around the JSON, trailing commas, single quotes, unquoted keys, raw line breaks in text, extra closing brackets, and simple type slips such as `"5"` for a number or one address where a list is expected. Anything with more than one reading still fails, including duplicate keys, cut-off text, missing closing brackets, several actions, unknown fields and out-of-range values. A repaired proposal is logged to `tool_events` with code `repaired`. Arguments you pass with `--tool` are never repaired.

### Tools the model chooses

With a model that uses the **Expanded** harness, such as Qwen 4 35B, the model decides for itself whether to use a tool before it answers. It can use up to six steps:

| Tool | What it does |
| --- | --- |
| `web_search` | Searches the public web. One search on its own is answered with quotes that Jarvis checks against the pages. |
| `read_webpage` | Reads one [page or PDF by its address](#reading-a-web-page). |
| `search_chats` | Searches [your other chats](#searching-your-other-chats). |
| `pc_info` | Reads the Windows version, memory, processor, graphics card (NVIDIA only), disk space, battery and the programs that use the most memory. It changes nothing. |
| `knowledge_search` | Searches your [Knowledge](#knowledge-panel) folders. |
| `find_files`, `read_document` | Find and read files in [your folders](#your-files-and-folders). |
| `change_files`, `undo_file_changes` | Move, copy, rename, delete or create files there, and take that back. Always asks. |
| `list_windows`, `control_app` | See your open windows, and open, switch to, arrange or close [apps](#windows-apps). |
| File, draft and email tools | The tools of the same name above. |

The model only chooses. These limits stay in Jarvis's own code:

- Every file or draft the model wants to save asks you first, also in a chat that read nothing from outside.
- Search terms pass the [privacy checks](#search-privacy-check). When they contain a word that you did not write in this message, Jarvis asks first if that word comes from a saved fact, or if the chat has read your files, documents or mail.
- Plan mode, `--offline`, "don't search", and the `[search]` settings remove the tools they rule out.
- A reply that claims a search, or an action such as setting a reminder, that no tool did is sent back once. A search claimed again is shown under a correction. The check looks for common English phrases.

A message that names its tool, such as "Search the web for…", "Read notes.md" or a [list step](#list-steps), still goes straight to it. A message with attached files, the quick overlay and "Hey Jarvis" use no tools. Other models keep the behaviour described next.

The chat history keeps a short note of each tool that ran, and the answer without its links, so a follow-up such as "and tomorrow?" works. `python -m tests.evals.chat_tools_eval` asks everyday questions with a stand-in web and mailbox and checks which tool each one used.

### Reading a web page

Paste an address, such as "What does https://docs.example.org/setup say about ports?". Jarvis reads the text of web pages, plain text, JSON, XML and PDF, in parts when the page is long. It opens only public addresses, does not sign in, and does not run a page's scripts, so a page that builds its text with scripts can come back empty.

An address can carry information in it. Jarvis opens one that you wrote in the message without asking. It asks first about any other address when the chat has read something private, when the address holds a word from something private, or when it read a web page and the address is not one that its search found. In Code mode it asks about every address you did not write once the agent has read your files. The settings that turn web search off turn this off too.

### Searching your other chats

Ask "What colour did we choose for the hallway?" or "What did I tell you about the lease?". Jarvis compares the words of your question with every saved chat of the project and reads the best five exchanges. It matches words, not meaning, so name something that was said. Messages you replaced by editing and deleted chats are not searched. What it finds counts as private: a later web search that could contain it asks first.

### Your files and folders

Ask for things such as "What's the biggest file in my Downloads?", "Rename the photos in Downloads by date" or "Put the invoices in Documents/Taxes". Jarvis uses the folders under `[files]` in the configuration file: Desktop, Documents, Downloads, Pictures, Music and Videos, wherever Windows keeps them, including OneDrive.

```toml
[files]
enabled = true
folders = ["Desktop", "Documents", "Downloads", "D:/Photos"]
```

- **Looking does not ask. Every change does.** The approval card lists every single file, with its old and new place, before anything happens. One yes covers that list only.
- **Nothing is overwritten.** When a name is taken, the new file gets a number, such as `a (2).txt`.
- **Deleted files go to the Recycle Bin.** In a OneDrive folder, the file also leaves your other devices. If Windows cannot recycle something, such as a very large file, Windows itself asks before it deletes it for good.
- **"Undo that"** takes back the last set of moves, renames, copies and new files. Restore deleted files from the Recycle Bin. A file that changed since stays where it is.
- A file that changed between the list and your yes is left alone, and the reply says so.
- One request can change up to 300 files. Renaming cannot change a file's type, and a new file can be `.txt`, `.md` or `.csv`.
- Photos are named after the date they were taken. When a photo does not record it, Jarvis uses the file's date and says so.

Off limits, also with your approval: Jarvis's own folder, everything outside the listed folders, those folders themselves, hidden and system files, and links to other places. Jarvis does not open files that look like keys or passwords. Reading an online-only OneDrive file downloads it.

The names and text of your files go only to the model on this computer. After Jarvis read them, it asks before a web search that could contain something from them. The record of changes for undo is `.jarvis/file-changes.jsonl`. `python -m tests.evals.pc_files_eval` tries 14 requests in a temporary folder.

### Windows apps

Ask for things such as "Open Spotify", "Switch to Notepad", "Minimize Chrome" or "Close the recipes window". Jarvis finds installed apps by their Start menu name and suggests similar names when none fits.

| Action | Asks first? |
| --- | --- |
| Open | Only when your message does not itself ask to open that app |
| Switch, minimize, maximize, restore | No |
| Close | Always. The card lists every window that would close. |

- Closing works like the X button, so an app can still ask you to save. Jarvis never forces an app to close, and says when a window is still open.
- "Close Chrome" means all its windows. Name one by words from its title to close only that one.
- Jarvis leaves its own windows alone. Windows does not let it close apps that run as administrator.
- Jarvis cannot click or type inside apps, or change Windows settings.
- Window titles can name people, files and pages, so Jarvis asks before a web search that could contain one.

[Plan mode](#plan-mode) allows only looking. To turn all of this off, set `enabled = false` under `[apps]` in the configuration file. [Voice commands](#quick-commands) have their own rules and never close anything.

### Replies without tools

Plain chat replies have no tools. If the model still writes tool-call syntax (such as `<function name=...>`), or a `[Jarvis ran ...]` note that only Jarvis writes after a real tool run, Jarvis hides it, retries once with a reminder, and otherwise shows the reply without the markup plus the request to send instead. Each case is logged to `tool_events` with stage `guard`, which diagnostics bundles include.

No web search runs during a plain reply either. The model is told to ask for one when a correct answer needs current public facts, such as prices or results. If it asks, or writes that it searched or is about to, Jarvis runs that search for your message, under the same privacy checks and settings as any automatic search. When it may not search, it asks the model once more, and shows "No web search ran for this reply" if the claim comes back. The check looks for common English phrases, so an unusual wording can pass.

The plain-chat prompt lists Jarvis's enabled features as passive reference, one line each, which the model is told not to describe unless asked. The Fastmail and exclusion-list lines appear only when the request mentions mail, email, Fastmail, Sent or the list, and the list-steps line only when it mentions a list, CSV, prospects, leads or outreach.

When you ask whether Jarvis can do something ("Is it possible to…", "Are you able to…", "How do I…", "What can you do?", or a "Can you…" request that runs no feature), the prompt lists every enabled feature instead, with a rule to answer from that list: say yes and name the features when they cover the request, together or one message at a time, and say Jarvis can't only for the part no feature covers. A question about Jarvis's features runs nothing and is never sent to web search. "Is it possible to…" counts as such a question only when it names Jarvis or one of its features.

| Tool | Scope |
| --- | --- |
| `file_read` | UTF-8 .md and .txt in `tools.source_root`, initially `fixtures/tool-inputs`. Takes a relative path or an absolute path inside that folder. |
| `draft_read` | One .md, .txt or .csv file in `tools.draft_root`, such as `marketing-exclusions.csv`. Takes a file name, `drafts/<name>`, or an absolute path inside the folder; anything else is refused with a list of the files there. A CSV gives the model its header, row count and first 20 rows; open the file to see all of it. Routed from a pasted drafts path or a request such as "show marketing-exclusions.csv". |
| `draft_create` | A single .md or .txt basename in `tools.draft_root`, initially `.jarvis/drafts`. Existing different content produces a conflict. |
| `clipboard_read` and `clipboard_write` | Explicit commands. Enable each operation separately in local TOML. Reads use empty arguments. Writes take a JSON `text` field and replace the Windows clipboard with plain text. |
| `mcp_read` | One explicitly selected alias for a configured MCP `text/*` or `application/json` resource (supports legacy `[tools.mcp]` and named `[tools.mcp_servers.<name>]`). |
| `mcp_list_tools` | Lists only operator-allowlisted tools on configured `[tools.mcp_servers.<name>]` servers (deny-by-default). |
| `mcp_call` | Calls an allowlisted tool on a configured MCP server. Tools not listed in `read_only_tools` are treated as writes: they require confirmation and are blocked in Plan Mode unless approved. |
| `email_search` | Up to 10 Fastmail emails that match a `query`, with a short preview of each. An empty query lists the inbox. |
| `email_read` | The text of the newest Fastmail email that matches a `query`. Attachments are named but not opened. |
| `email_draft_create` | One new email in the Fastmail Drafts folder. Jarvis never sends it. Refused when a recipient [opted out or bounced](#who-can-get-a-draft). |
| `list_gather` | A new CSV list in the drafts folder, from a public web search or from Fastmail mail. See [List steps](#list-steps). |
| `list_compare` | A new CSV with the rows of one list that do or do not match another, by email, domain or name. |
| `list_write_emails` | One outreach email per row of a list, saved to `<list>-emails.csv`. |
| `list_email_drafts` | One Fastmail draft per email in a `-emails.csv` file. Jarvis never sends them. |
| `batch_run` | One script that does the same work for every row or file. See [Batch scripts](#batch-scripts). |

Local file, draft and clipboard payloads are bounded to 12,288 UTF-8 bytes, except CSV files read by `draft_read`, which may be up to 2 MiB. Windows paths are checked at execution, including junctions and linked files. Writes require an active objective. Retry an explicit mutation with the same `--intent-id` and arguments to get its prior receipt. The same explicit arguments also deduplicate by default within that objective. Use a fresh intent ID to intentionally set the clipboard to text that Jarvis already wrote earlier. If a process was interrupted during a write and the result is uncertain, Jarvis reports `outcome_unknown` on retry. It reports the same when Fastmail may have saved a draft but its answer never arrived, and does not save that draft again. Check the resource before creating a new intent.

By default, each role shares the enabled capabilities. Set a role's complete allowlist under `[tools.roles]`, for example `admin = ["file_read", "draft_create"]`. Configure stdio MCP servers in `jarvis.local.toml`. Jarvis negotiates MCP protocol versions `2025-11-25`, `2025-03-26`, and `2024-11-05`, accepts `text/*` and `application/json` payloads bounded by the active context/config limits, drains server `notifications/*`, captures bounded stderr diagnostics (last 2 KiB) on startup or protocol failures, and cleans up every child process tree with a Windows Job Object.

For multiple named servers with tools and resources (deny-by-default — only explicitly listed tools and resources are exposed):

```toml
[tools.mcp_servers.docs]
command = ["C:/Path/To/mcp-server.exe"]
read_only_tools = ["search_docs"]
tools = ["create_note"]
resources = { manual = "reference://team/manual" }
env = ["DOCS_API_KEY"]          # optional allowlist of host env vars to forward
timeout_seconds = 10.0          # optional per-server call deadline
idle_seconds = 60.0             # optional idle session shutdown (restarts on crash)
allow_shims = false             # set true to resolve .exe/.cmd shims safely from PATH
```

Single-resource `[tools.mcp]` remains supported for backward compatibility:

```toml
[tools.mcp]
command = ["C:/Path/To/mcp-server.exe"]
alias = "manual"
uri = "reference://team/manual"
```

Run `ask 1 --tool mcp_read --arguments-file .jarvis/mcp-args.json` with `{"source":"manual"}` in the arguments file, or use `mcp_list_tools` and `mcp_call` with configured `[tools.mcp_servers.<name>]` entries. Every MCP read marks the turn as tainted (`mcp`), and non-read-only MCP tools require `confirm_write` approval and are blocked in Plan Mode unless approved. Servers have 15 seconds to start and answer initialization; each call must finish within its deadline. Fixed executables run under your account, so select only servers you trust. [MCP stdio transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) · [MCP resources](https://modelcontextprotocol.io/specification/2025-11-25/server/resources)

For interactive browser automation, enable the pre-wired `[tools.mcp_servers.browser]` table (or configure any named server with `kind = "browser"`):

```toml
[tools.mcp_servers.browser]
enabled = true
kind = "browser"
allow_shims = true
command = ["npx.cmd", "-y", "@playwright/mcp@0.0.88", "--headless", "--isolated"]
read_only_tools = ["browser_navigate", "browser_navigate_back", "browser_snapshot", "browser_wait_for", "browser_console_messages", "browser_network_requests", "browser_close"]
tools = ["browser_click", "browser_type", "browser_fill_form", "browser_select_option", "browser_press_key", "browser_drag", "browser_handle_dialog"]
timeout_seconds = 30.0
idle_seconds = 120.0
allowed_origins = []  # Optional strict origins such as ["http://127.0.0.1:3000"]
```

Hardened browser servers enforce four invariants in code: mutating tools (`browser_click`, `browser_type`, `browser_fill_form`, `browser_evaluate`, `browser_file_upload`, etc.) cannot be placed in `read_only_tools` and always require `confirm_write` approval; every URL argument and proxied network destination must satisfy `public_url()` / `resolve_public()` unless its exact origin is listed in `allowed_origins`; browser contexts stay isolated from your daily browser profile (`--isolated`, a per-session ephemeral directory cleaned on close, and profile-attachment flags like `--user-data-dir`, `--cdp-endpoint`, `--extension`, and `--storage-state` are rejected); and every browser call marks the turn with both `web` and `mcp` taint while keeping output inside `untrusted_message()` (`source="webpage"`). Once a chat has read private content, such as a file or email, opening an address that you did not write asks first. In Code mode, each click or entry asks every time.

The example names an exact version of the browser tool. Keep it that way, because `@latest` can download new code each time it starts.

The email tools turn on when a Fastmail token is set. See [Credentials](#credentials). To change the defaults, add a `[tools.fastmail]` section to local TOML with any of `enabled`, `url`, `token_env`, `from_address` and `timeout_seconds`. Jarvis calls only Fastmail's `search_email`, `read_email` and `draft_email` tools. Ask "Search my sent folder and create a marketing exclusion list" to scan Sent mail (up to 1,000 emails by default, 5,000 at most) and merge every To and Cc address into `marketing-exclusions.csv` in the drafts folder under the state directory. The list only grows, leaves out your own addresses and has the columns `email`, `name`, `times_emailed` and `last_emailed`. Queries use Fastmail search filters such as `from:alice is:unread after:7d`. Requests about your mailbox are never sent to web search. The local model reads the email text. Saved history keeps the answer with email addresses masked, plus a short note of what Jarvis ran, but never the email text, so name the email again in a follow-up question about its contents.

Tool source text appears in the explicit result or in a separate, tool-disabled model answer request. It stays out of system instructions and saved turn history. A completed tool turn is saved with a short note built from the receipt, such as the tool name, status, target and counts, followed by the answer with email addresses masked, so later turns know the action ran. The transcript still shows the reply as you saw it. Chat requests and the tool proposal step also get a short session-state block of at most 600 bytes, built by Jarvis: the objective's five newest completed actions (tool, status, short target with addresses masked, time) and the ten newest files in the drafts folder (name, size, modified time, data rows for .csv). The proposal step uses it to decline a request for an action that already ran, unless you ask to run it again. Use `tool-events ID` to inspect route, proposal and outcome codes. The events omit user text, tool arguments, clipboard contents, resource paths and model call IDs.

### Approval after reading outside content

Once a chat reads web pages, email, files, the clipboard, an MCP source or your knowledge documents, Jarvis cannot write a file, save a draft or change the clipboard until you approve that action. The check is in code, so nothing in the content or the model's reply can skip it. In the window, an approval card shows what would be saved. In a terminal, type `approve`. Any other answer, or input that is not available, saves nothing.

- The mark stays for the rest of the chat, including text captured by the quick overlay. If Jarvis read an email or answered from a web page earlier in a chat, every later save from that chat asks first. A new chat starts without the mark, and so does editing a message from before the read.
- All files and CSV lists count, including ones you made, because Jarvis cannot tell where their contents came from.
- Tools started with `ask --tool` follow the mark of their chat too. `outreach draft --save-draft` asks when `--query` used your knowledge documents.
- Each list step that saves something asks once. `list_email_drafts` asks once for the whole batch.
- A batch script always asks, whatever it read, because the model wrote it. It asks once for each CSV, once for all text drafts and once for all emails, and saves nothing until you have approved them all.
- Voice requests cannot show a card, so these actions are refused with a message to type the request instead.
- Workspace edits and the project checks they run after the edit always need approval, whatever the turn read. A check the planner runs while it investigates does not ask first, and runs your project's own code.

`tool_events` records each answer with stage `confirm`.

## Plan mode

Press **Plan** under the text box to make Jarvis read-only in that chat. It can then read files in its allowed folders, drafts, email and the web, but every tool that saves something is refused, and so are [voice commands](#quick-commands) that open apps or change windows. The check is in code and also covers voice requests and tools started from a terminal.

A request that needs a change produces a plan, which opens in the Artifacts pane. It lists up to 8 steps with the exact details each tool will get. You can edit those details, leave steps out, approve or reject.

- **Approve** runs the steps in order. It covers that plan only: plan mode stays on, also when the plan stops part-way, until you press **Plan** again. The model is not asked again about what a step does. Steps that save content the plan could not show, such as rows found on the web or emails written later, still ask before they save.
- **Reject** changes nothing and leaves plan mode on.
- A message sent while the plan waits replaces it with a new plan.

A question gets a normal answer. After reading files or email, the planner cannot search the web, so their content cannot end up in a search. A plan that stopped part-way can be [resumed](#resume-a-run) and does not repeat finished steps. Code edits do not use a plan, because they change no files until you approve the diff. In a code edit's chat, plan mode also refuses the investigation checks that [run your project's code](#review-changes-to-a-local-project).

In a terminal:

```powershell
.\.venv\Scripts\python.exe -m jarvis exec --plan "Write emails for each row in clinics.csv"
.\.venv\Scripts\python.exe -m jarvis task plan 1 on
```

## Checks before work is complete

Some work counts as complete only when a check in Jarvis's own code passes. The model is never asked. The result is kept on the task. `jarvis task complete ID` runs the checks again and refuses while one fails.

**Code.** After an approved edit, the project's tests and linter must pass. Jarvis picks them from the project's files before the edit and shows them with the diff, marked "must pass":

| Project has | Must pass |
| --- | --- |
| `test_*.py` or `*_test.py` files | `pytest -q` |
| Ruff or Flake8 settings | `ruff check .` or `flake8` |
| `test` or `lint` scripts in `package.json` | `npm test`, `npm run lint` |
| `Cargo.toml` | `cargo test` |
| `go.mod` | `go vet ./...`, `go test ./...` |
| A .NET solution or project | `dotnet test` |
| Only Python files | The built-in source check |

Edits to documentation alone need no check. To choose the commands yourself, list them for the folder in `jarvis.local.toml`. They replace the ones above:

```toml
[hooks]
timeout_seconds = 300

[hooks.code]
"C:/Projects/sample" = [[".venv/Scripts/python.exe", "-m", "pytest", "-q"], ["ruff", "check", "."]]
```

If a check fails, or its program is not installed, the edits stay in place but the run is marked as failed and can be resumed. Resuming runs the checks again. A later fix cannot drop a check that an earlier edit needed.

**Outreach.** After **Write emails** or **Save Fastmail drafts**, every row of the list must match exactly one draft that passes the same rules as when it was written, such as the product name, word limit and links setting. After saving to Fastmail, each draft must also have been saved there. Rows that the outreach ledger blocks, and rows you left out when approving, count as done. A row without a valid email address does not. In a chat the reply ends with "Not complete" and the rows that are missing. In a plan, writing continues until the whole list is done, and the plan fails if rows are still missing.

## The Artifacts pane

Plans, code diffs, batches of Fastmail drafts and CSV lists open in a pane beside the chat when they need your approval. The chat shows a card that links to the pane.

| Artifact | What you can change before you approve |
| --- | --- |
| Plan | The details of each step. Clear a step to leave it out. |
| Code diff | The new text of each file. Clear a file's check box to leave it out. |
| Email drafts | To, Cc, Bcc, subject and body. Clear an email to leave it out. |
| CSV list | Any cell. Clear a row to leave it out. |

**Approve with changes** saves your version, and the result says what you changed. **Reset** goes back to what Jarvis proposed. The back arrow shows all artifacts and keeps your changes. Before an email batch is written, the pane lists the recipients. There you can leave people out but not edit them.

Emails you leave out are offered again the next time you save drafts from the same file. CSV files that Jarvis saved since it started are listed too, and you can edit them and press **Save file**. If the file changed after you opened it, Jarvis does not overwrite it. An edited diff still has to pass the same file checks as the original before anything is written.

Approvals without an artifact, such as a clipboard change, keep their buttons in the chat. `jarvis runs approve` accepts the content as proposed.

## Redirect a run

You can type while Jarvis is working:

- **Enter** redirects the run. Jarvis finishes the current step, such as one tool call or one email, and follows your message from the next step on.
- **Alt+Enter** sends the message as the next request when the run is done.

Messages wait above the text box until Jarvis takes them, and you can edit or remove them there.

| Run | What Enter does |
| --- | --- |
| Code edit | The next step sees your message. If a diff is waiting for approval, Jarvis withdraws it and proposes a new one. |
| Writing emails | The emails not yet written follow your directions. |
| Tool request or web answer | The message is used in the tool choice or the answer that comes next. If it needs a tool or search of its own, the current request ends after the tool call and yours runs next. |
| Plain reply | The reply finishes first, then your message is sent. |

A message that a run finishes without using is sent as your next request, in the chat where you typed it. If you press **Stop** or the run fails, waiting messages go back into the text box.

## Attach files to a message

The paperclip adds PDF, `.docx` and UTF-8 text files to a message. PDF and Word files can be up to 25 MiB, and text files up to 1 MiB. A long file is shortened to the parts that best match the question. If a file cannot be read, nothing is sent and the draft stays in the composer.

- A message with files never searches the web and runs no tools.
- The files go with that message only. Their names are saved in the chat, but their text is not, so attach them again for another question, or to edit or regenerate the message after a restart.
- Files sent while Jarvis works wait for the next turn, because a running task takes only text.

## Run jobs without the window

`jarvis exec` runs one request or job and exits. It needs no window, uses the model server the window already started or starts the active model itself, and keeps the PC awake until it is done.

```powershell
.\.venv\Scripts\python.exe -m jarvis exec "Write emails for each row in clinics.csv"
.\.venv\Scripts\python.exe -m jarvis exec --workspace "C:\Projects\example" "Rename the default label to DISPLAY_LABEL"
.\.venv\Scripts\python.exe -m jarvis exec --job mail-triage --limit 20
```

A request starts a new chat unless you add `--task ID`. `--mode`, `--online` and `--offline` work as in `ask`. `--plan` turns on [plan mode](#plan-mode) first. `--json` prints one event per line. The exit code is 0 when the run is done, 1 when it failed, 3 when it waits for your approval and 130 when it was stopped.

`jarvis exec` never approves anything. When a run reaches an action that needs approval, it saves the request and exits with code 3. An open window shows the request within about a second, and otherwise the next time it starts, under **Artifacts**. Approving it there continues the run in the window. You can also answer in a terminal:

```powershell
.\.venv\Scripts\python.exe -m jarvis runs list
.\.venv\Scripts\python.exe -m jarvis runs show 1a2b3c4d
.\.venv\Scripts\python.exe -m jarvis runs approve 1a2b3c4d
.\.venv\Scripts\python.exe -m jarvis runs deny 1a2b3c4d
```

An approval covers exactly the content shown. If the content is different when the run continues, Jarvis asks again.

### Mail triage

`--job mail-triage` reads up to `--limit` unread inbox emails (20 by default, 50 at most), or the mail that `--query` matches. The local model puts each one under "Needs a reply", "Worth reading" or "Can wait" with a one-line summary, and writes a short reply where a person is waiting for an answer. The report is saved in a chat named Mail triage. All reply drafts then wait for one approval, and are saved to Fastmail Drafts only after it. Nothing is sent. Anything only you can decide is left in [square brackets] in the draft. No reply is saved for a sender who [opted out or bounced](#who-can-get-a-draft), or for no-reply addresses, and an email that already has a triage draft is left out next time.

To run it on weekday mornings once the PC has been idle for 10 minutes, register a Windows scheduled task from the Jarvis folder:

```powershell
$action = New-ScheduledTaskAction -Execute "$PWD\.venv\Scripts\pythonw.exe" -Argument '-m jarvis exec --job mail-triage' -WorkingDirectory "$PWD"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At 7am
$settings = New-ScheduledTaskSettingsSet -RunOnlyIfIdle -IdleDuration 00:10:00 -IdleWaitTimeout 02:00:00 -DontStopOnIdleEnd -StartWhenAvailable
Register-ScheduledTask -TaskName 'Jarvis mail triage' -Action $action -Trigger $trigger -Settings $settings
```

The task runs while you are signed in to Windows. Add `-WakeToRun` to the settings to wake a sleeping PC. `Unregister-ScheduledTask -TaskName 'Jarvis mail triage'` removes it.

### Resume a run

Chat replies, list steps, code edits and mail triage store each finished step in `.jarvis/jarvis.sqlite3`. After a crash or restart, the **Tasks** panel lists what was cut off, with **Resume** and **Dismiss**. In a terminal, use `jarvis runs resume ID` or `jarvis runs cancel ID`. `resume` also continues a failed run.

- An email batch continues with the next email. Finished emails are not written again.
- A code edit keeps the files it read and the diff you approved. A file that was half written when Jarvis stopped is completed. A file that someone else changed stops the edit.
- If Jarvis stopped while a Fastmail draft was being saved, it cannot tell whether the draft exists. It reports that one so you can check Fastmail Drafts, and does not save it twice.
- A reply with attached files or images, voice turns and screen reviews cannot be resumed.

Each run's events are kept for 30 days after it ends. `jarvis runs show ID` prints them.

## List steps

The list steps build and work on CSV lists in the drafts folder, one step per message. Each step saves its result as a new file, so the next message can name it, or say "that list" for the newest suitable one. Jarvis runs a single step per message and does not suggest the next one. A message that asks for several steps at once ("Find all physio clinics in Leeds and remove anyone I've emailed") runs nothing, and the reply says which steps it needs. Matching, fetching and saving happen in Jarvis's own code; the model only fills in each step's details and writes the email text.

| Example request | Step | Result |
| --- | --- | --- |
| "Find all the donut shops in Leeds", "Gather physio clinics in Leeds" | Gather from the web | `donut-shops-in-leeds.csv` with `organization, domain, email, email_type, website, source_url, found_on` |
| "List everyone who has emailed me about donuts" | Gather from mail | `mail-senders-donuts.csv` with `email, name, domain, emails, last_email` |
| "Remove anyone I've already emailed from that list" | Compare, keeping rows not in `marketing-exclusions.csv` | `<list>-not-in-marketing-exclusions.csv` |
| "Which of those shops are in mail-senders-donuts.csv? Match by domain" | Compare, keeping matches | `<list>-in-<other>.csv` |
| "Write intro emails for that list" | Write emails | `<list>-emails.csv` with `email, organization, subject, body, status` |
| "Put those in my Fastmail drafts" | Save Fastmail drafts | One draft per written email. Nothing is sent. |

Plain "Find donut shops in Leeds" is still a web search question. To build a list, use a collecting verb (gather, collect, compile, build) or say all, every, list or contacts.

**Gather from the web** runs one [public search](#public-web-search) and keeps up to 20 organisations, one per domain. Directory, map, review and social sites are left out. For each organisation Jarvis opens the home page and one same-site contact or about page, one page at a time, and skips any page the site's `robots.txt` disallows for Jarvis. It reads the site name and the email addresses on those pages, including the footer and `mailto:` links. It keeps addresses on the site's own domain, or a personal mailbox address (such as Gmail) when the site shows none, and drops no-reply, placeholder and web-platform addresses. `email_type` is `general` for shared inboxes such as `info@` and `named` otherwise. An organisation with no public address is still listed, with an empty `email`. The whole step stops after 2 minutes. The search terms go through the same privacy checks as web search.

**Gather from mail** needs Fastmail. `senders` reads From in mail matching a Fastmail search; `recipients` reads To, Cc and Bcc in Sent mail, like the exclusion list. Your own address is left out. Up to 1,000 emails are scanned by default and 5,000 at most.

**Compare** reads two CSV files in the drafts folder. The email column is one named `email` (or similar), or else the column where most values are addresses. Domain matching uses a `domain`, `website` or `url` column, or the email domain, reduced to the registrable name (`mail.shop.co.uk` becomes `shop.co.uk`) with a short built-in list of country endings rather than the full public suffix list. Personal mailbox domains such as `gmail.com` never match on domain. Name matching ignores case, punctuation and words such as Ltd and Inc, and is exact otherwise. `keep` is `matches`, `non_matches` or `all`, which adds a `matched` column of `yes`, `no` or `unknown` (no value to compare). Mail sent through a mailing service from a different domain will not match on domain.

**Write emails** needs the local model and `product.name` in project memory, and uses the same drafting rules as `outreach draft` (word limit, links setting, required citations). Each listed address is added to the outreach ledger, with the list file and source page as its source, so the ledger's checks apply: a contact who opted out, bounced or was already contacted is saved with a `skipped:` status and no email. Jarvis writes up to 10 emails per message (25 at most) and adds them to the same `-emails.csv` file, so asking again continues with the rows that have none. An email the model does not finish is left for the next request. One request, including a whole plan, can spend up to 30 minutes and 500,000 tokens (prompts and replies) before it stops, not counting waits for your approval. The emails written by then are saved, and resuming the run or asking again writes the rest.

**Save Fastmail drafts** creates one draft per row with status `written`, up to 25 per message. Each draft is recorded by file, address, subject and body, so asking again never creates a duplicate. Emails that the [outreach rules](#who-can-get-a-draft) block are left out and the result says why. If you changed a recipient to a blocked address, the row is offered again the next time.

### Who can get a draft

Jarvis checks every email draft against the outreach ledger before it asks you to approve, and again as it saves, with any To, Cc or Bcc address you changed.

| Draft | Not saved when |
| --- | --- |
| Outreach: batch scripts, **Save Fastmail drafts** and `outreach draft --save-draft` | A recipient opted out, bounced or was already contacted, or someone else at the same domain has outreach history |
| Everyday mail: a single draft from a chat or plan, and mail triage replies | A recipient opted out or bounced |

- Someone who replied can still get an outreach draft. Personal mailbox domains such as `gmail.com` do not count as an organization.
- An outreach draft is recorded in the ledger for its To addresses when it is saved, so later outreach treats them as already contacted even if you never send it. Everyday mail is not recorded.
- Drafts from one batch script, from one list in the same chat, or for one person in the same objective do not block each other. You can still reword a row or save a list in parts.
- An address the ledger cannot check, such as one with non-English letters, gets no outreach draft.

## Batch scripts

For work that repeats, the model writes one short Python script and Jarvis runs it, instead of calling the model again for every row. A mail merge over 40 rows needs one model call.

Jarvis uses a script when the first line of your message names one or asks for the same work on every row:

- "Do a mail merge for each row in shops.csv with this template:", followed by the template
- "For each row in shops.csv, add a greeting column and save it as greetings.csv"
- "Run a batch script on shops.csv that counts the shops in each city"

"Write intro emails for each row in shops.csv" is still the **Write emails** list step, where the model writes every email separately from project memory. "Write a Python script that…" is a request for code, so nothing runs.

A script can call these functions, within the same folders and role permissions as the tools of the same name:

| Function | Result |
| --- | --- |
| `read_csv(name)` | Every row of a CSV in the drafts folder |
| `file_read`, `draft_read`, `email_search`, `email_read` | Text, as from the tool |
| `save_csv(name, rows)` | A new CSV in the drafts folder. An existing file is never replaced. |
| `draft_create(name, content)` | A new .md or .txt draft |
| `email_draft_create(to, cc, bcc, subject, body)` | A Fastmail draft, never sent |
| `print(...)` | Text shown to you under the result. It is not included in later prompts. |

Scripts cannot search the web, use the clipboard or call the model, so wording comes from your template.

**Saving.** What a script saves is only collected while it runs. You then review it in the Artifacts pane, where you can change or leave out emails and CSV rows. If a script fails, nothing has been saved, and the model gets up to two tries to correct it. A script in an approved plan is not changed, so the plan stops there instead. Emails that the [outreach rules](#who-can-get-a-draft) block are left out, and the result says how many and why. Identical drafts are saved once per chat. A resumed run does not run the script again.

**Limits.** A script can make 1,000 tool calls and save 100 emails, 100 text drafts and 10 CSV files. It stops after 5 minutes, 20 seconds of processor time or 256 MB of memory.

**Sandbox.** Jarvis checks the script before it runs. Only basic Python is allowed, with a fixed list of functions and text, list and dict methods. Import lines are ignored. The script runs in a separate process with no access to your keys or environment, under Windows limits on memory, processor time and starting programs. That process refuses to open files or connections, and passes every tool call back to Jarvis, which checks it. It still runs under your Windows account, so the protection comes from these checks rather than from a separate user or virtual machine.

## Skills and folder rules

Skills and folder rules are Markdown files with your own instructions. Jarvis reads them only for a request that needs them. They go next to that request and never into the system message, so the model server can keep reusing the processed chat. They are not saved in the chat.

### Skills

A skill describes how you want one kind of work done. Save it as `.jarvis/skills/<name>.md` or `.jarvis/skills/<name>/SKILL.md`:

```markdown
---
name: clinic-outreach
description: Intro emails to clinics
triggers: clinic list, mail merge
---
Mention the clinic's city in the first sentence.
End every email with "The Example Team".
```

A skill loads when your message starts with `/clinic-outreach`, or when its first line contains one of the triggers. Jarvis loads up to two skills for a message. Each can be up to 6 KB. `jarvis skills` lists them and names any that cannot be used. "What can you do?" lists them too.

Skills apply to chat, tools, plans and the emails that **Write emails** writes. Web answers, screen reviews and code edits do not use them. To keep them in another folder, set it in `jarvis.local.toml`. It cannot be inside the drafts folder, because Jarvis saves files there.

```toml
[skills]
root = "D:/Jarvis/skills"
```

### Folder rules

An `AGENTS.md` or `CLAUDE.md` file holds rules for the folder it is in. When a folder has both, Jarvis reads `AGENTS.md` first and then `CLAUDE.md`.

| Folder | Used for |
| --- | --- |
| A project you select for code edits | Every step of the edit. The rules of a subfolder are added once Jarvis opens something in it. |
| The drafts folder | List steps, batch scripts, plans and drafts |
| The source folder | Reading a file there, with the rules of each folder on the way to it |

Up to 4 KB of rules is used for each folder, shared by its two files. Rules say how to do the work. They cannot widen what Jarvis may access, skip an approval or drop a required check. For a project you did not write, read its `AGENTS.md` and `CLAUDE.md` first, because Jarvis follows them when proposing edits. `draft_create` cannot create either file.

## Request dumps

To trace a model failure to the exact request, add this to `jarvis.local.toml` and restart Jarvis. It is off by default.

```toml
[diagnostics]
dump_requests = true
```

Jarvis then writes one JSON file per model request to `.jarvis/diagnostics/requests/` (under the state directory) and keeps only the newest 50. Each file names the request path (`plain_chat`, `tool_proposal`, `tool_answer`, `web_answer`, or `other` for screen review and benchmarks) and holds the messages sent, the tool definitions or JSON envelope schema, `tool_choice`, the sampling settings, the context budget plan per bucket, and the reply's text, reasoning length, finish reason and tool calls. `tool_markup_in_text` is true when the reply's plain text contains tool-call markup. A request that fails records the error instead of a reply. Inline image data is left out. The Diagnostics tab shows whether dumps are on, the folder and how many files it holds.

These files are private and stay on this computer. They contain your prompts, replies, and the text of any email, file or web page Jarvis read for the request. Jarvis never uploads them and diagnostics bundles leave them out. Do not share them. Turn the setting off and delete the folder when you finish.

## Ollama comparison

With a local Ollama server running and the comparison tag installed, use the same 4K fixture suite.

```powershell
ollama pull qwen3.5:9b
py -3.11 -m jarvis --backend ollama probe
py -3.11 -m jarvis --backend ollama bench --out .jarvis/ollama-4k.jsonl
```

The adapter records the installed tag's digest, reported quant, context and VRAM bytes when available. Treat the tag run as a comparison of complete runtime configurations. Keep it separate from the matched CUDA GGUF comparison. See the [Ollama chat API](https://docs.ollama.com/api/chat) and [running-model metadata](https://docs.ollama.com/api/ps).

## Credentials

```powershell
py -3.11 -m jarvis credentials set fastmail
py -3.11 -m jarvis credentials status
```

`set` asks for the Fastmail or Brave key without showing it, or reads one line from a pipe. `import` stores the key Jarvis already reads from TOML or the environment, `status` shows where each key comes from, and `delete` removes a stored one. A change applies to the next request without a restart.

Stored keys are in `credentials` under the state directory, encrypted by Windows data protection (DPAPI) for your account. Jarvis looks there first, then at `token` under `[tools.fastmail]`, then at `FASTMAIL_MCP_TOKEN` (or the variable named by `token_env`), `BRAVE_SEARCH_API_KEY` and `BRAVE_API_KEY`. A key from TOML or the environment passes through the main process once at startup, where it is encrypted in memory and removed from the environment, so the model server, project checks and MCP servers do not inherit it. A stored key never enters the main process after you set it.

Only the credential process decrypts a key. Jarvis starts it on first use, talks to it over private pipes and stops it on exit. It accepts five actions: open a Fastmail connection, search mail, read one email, create a new draft, and run one Brave search. The Fastmail URL and sender are fixed when it starts and the Brave address is built in, so a request cannot choose a destination or a header. It removes the key from any reply that contains it. To add a service, add it to `SERVICES` in `jarvis/credentials.py` and its actions to `ACTIONS` in `jarvis/credential_broker.py`.

This keeps keys out of prompts, logs, request dumps, tool results and child programs. It does not protect them from other code running under your Windows account, which can ask Windows to decrypt the same files.

## Public web search

Web search works without an account or key. By default (`[search].provider = "auto"`), Jarvis sends the search terms to [Exa's hosted search](https://exa.ai/docs/reference/exa-mcp), which has an unpublished free rate limit and needs a direct IPv4 connection. When Exa fails, is too slow or finds nothing, the same terms go to [Parallel's hosted search](https://parallel.ai/blog/free-web-search-mcp), which is also free without a key and has its own unpublished limit. With a Brave key the order is Brave, Exa, Parallel. A service that just failed is tried last for two minutes.

Set the provider to `exa`, `parallel` or `brave` to always use only that one, or `fallback = false` to keep `auto` without the backups.

To use Brave instead, store a key with `jarvis credentials set brave`. See [Credentials](#credentials). Use the [Brave Search API dashboard](https://api-dashboard.search.brave.com/) to obtain a subscription token. Jarvis sends it only to Brave’s [Web Search POST endpoint](https://api-dashboard.search.brave.com/api-reference/web/search/post). Keep the token out of TOML, prompt text, and command arguments.

```powershell
py -3.11 -X utf8 -m jarvis search "Government of Canada prime minister"
py -3.11 -X utf8 -m jarvis task start "Check current public information"
py -3.11 -X utf8 -m jarvis ask 1 --text "Who is Canada's current prime minister?"
py -3.11 -X utf8 -m jarvis ask 1 --text "Verify the latest stable Python release"
py -3.11 -X utf8 -m jarvis ask 1 --text "Explain binary search" --offline
```

Use your objective ID in place of `1`. `search` returns JSON with extracted evidence, source metadata, request counts and elapsed lookup time. `ask` uses the local model to select source-backed lines and places clickable citations next to them. All four role presets can search.

Jarvis recognizes requests such as “search,” “look up” and “verify.” Automatic routing combines a small list of freshness words with topics like versions, fares, results and officeholders. `--online` forces a lookup and `--offline` disables it for the turn. Set `[search].automatic = false` to keep explicit lookup available and turn off freshness routing. Set the provider to `off` to disable search for the project.

Only standalone public terms belong in a search. Jarvis builds its default query from the current single-line request and screens for common private references. `--public-query` supplies the exact public topic when the local prompt includes private context. It can be used up to twice. File-backed prompts and multiline messages require separate public terms for a lookup. For example, `ask 1 --file private-notes.txt --public-query "Ontario public ferry fare policy"` keeps the file out of the provider request. For `search`, add a second query with `--also`.

### How an answer is made

With the **Expanded** harness, an answer goes through these steps:

1. **Read.** Jarvis reads up to four result pages at the same time. When fewer than three can be read, it asks the search service for its own copy of up to three that failed.
2. **Compare.** The model first says how the pages relate, and that shapes the answer: one clear answer, several right ones that depend on something, older pages that are out of date, or a real dispute, where it gives each side and picks none.
3. **Answer.** It writes one to four short statements and names the numbered sentences behind each one.
4. **Check.** Every number must stand in those sentences or the question. A statement that is not nearly a copy of a sentence is then judged by its meaning, in a separate request that sees only the related sentences. A statement that fails is left out. If that removes the answer itself, the model reads the pages once more, told what was wrong.
5. **Search again.** When the pages do not answer the question, the model can propose one better search. It runs only if it passes the privacy checks and holds nothing you wrote that the first search left out.

If it still has no answer, Jarvis says so and shows what the pages say or links the closest ones. The check catches most mistakes, not all, and it cannot tell that a page itself is wrong. To skip the check by meaning and compare words instead, which is faster, set `web_statements = false` under `[decisions]`.

The design follows published work: naming the kind of conflict ([Cattan et al., 2025](https://arxiv.org/abs/2506.08500)), checking each statement against its source ([MiniCheck](https://arxiv.org/abs/2404.10774)) and searching again when the results fall short ([Corrective RAG](https://arxiv.org/abs/2401.15884)).

Other models copy whole sentences as quotes, and Jarvis shows only those that match the page.

`python -m tests.evals.web_answers_eval --pages FOLDER` asks real questions on the live web. It has a practice set and a held-out set, which prints only totals.

### Search privacy check

Every search, from the window or the command line, passes two checks before it is sent. The first looks for common private patterns, such as email addresses, file paths, access keys and the word "confidential". The second is a small classifier on your computer that judges whether the terms are about private people or business, such as "overdue invoice for" a named customer.

The second check makes mistakes both ways. On 105 test queries it was not trained on, it stopped 42 of 45 private ones and wrongly stopped 6 of 60 public ones. Most of those were names it did not know or recent news. Do not rely on it to catch everything. If you started the message with words such as "look up" in the window, Jarvis then asks whether to send the search anyway. A search with a private pattern, such as an email address, is never sent. Otherwise, word the search differently.

It uses the same embedding model as Knowledge, which Jarvis downloads from Hugging Face the first time either one needs it. If the model cannot be downloaded or loaded, Jarvis sends no search and says so. To search with the pattern check only, set `privacy_check = false` under `[search]`.

The classifier was trained on made-up queries. `python -m tests.evals.query_privacy_eval` measures it.

### Search limits

The default budget allows two queries and five page requests including redirect hops, with 12 seconds for the lookup and four seconds per request. Reduce those limits in `[search]` as needed. The fetcher reads up to four pages at the same time and uses the start of a page that is longer than `page_bytes`. It stops at four readable pages, or at three when the rest are slow. It follows public HTTP(S) destinations, extracts readable HTML or plain text and tries to cover distinct publishers. Jarvis checks citation IDs and selected lines against the supplied passages. Search snippets are shown as unverified partial evidence. The model receives page text, or the search service's excerpts when no page can be read, and the reply then says so. The pages stay out of saved history and durable memory. When the [model chooses tools](#tools-the-model-chooses), the answer is kept for follow-up questions, and otherwise the whole search turn stays out. Tool events record route and outcome codes.

Press **Ctrl+C** during lookup or inference to cancel. New clients can call `jarvis.turns.Turns.ask` with a cancellation event. Web replies provide `spoken_text` for narration and `text` with clickable citations for transcripts. Voice and desktop chat use this same turn entry point.

For a no-network run, copy the config to a temporary file in the project folder and set `[search].provider = "fixture"`. The fixture question `What is the current Cedar Ferry fare?` uses synthetic evidence. Run `py -3.11 -X utf8 -m unittest tests.test_web_search -v` to test the CLI against the deterministic provider and model-response fixtures without credentials or model weights.

## Quick overlay

Press **Ctrl+Alt+J** in any app while Jarvis is running, including from the notification area. A small window opens on top with what you were looking at, ready for a question. Press **Enter** to ask, and **Esc** or the shortcut again to close it. Closing stops an answer that is still being written.

The overlay can send three things with your question. It picks the first one it finds, and you can click any of them to add it or leave it out:

1. **Selected text** in the active window.
2. **Clipboard** text, if you copied it in the last minute. Older text is offered but not picked. Text that an app marks as private, as password managers do, is never offered.
3. **Window**: the active window's controls and text, read the same way as in [Windows screen review](#windows-screen-review).

Selected text and the clipboard are limited to 8,000 characters each. Jarvis only reads the other app. It sends it no keys and does not change the clipboard. Some apps do not report a selection to Windows, so copy the text first in those. No picture is taken, so an app that draws its own content may offer nothing.

Questions with captured text are answered by the local model and never searched on the web. Leave every item out to let a question use web search. The overlay runs no tools. Each time it opens it starts a new chat, saved with your questions and the answers but not the captured text. The arrow button opens that chat in the main window, where actions that use it [ask for approval](#approval-after-reading-outside-content).

To change the shortcut, edit the configuration file and restart Jarvis. Use Ctrl, Alt, Shift or Win with a letter, digit, F key or Space, or `"off"`. Jarvis shows a message at startup if another app already uses the shortcut.

~~~toml
[overlay]
hotkey = "Ctrl+Alt+J"
~~~

## Windows screen review

Jarvis reads a window's controls from the Windows UI Automation tree first: control types, names, text values, states and which control has focus. The loaded chat model answers from that list, so it needs no image support, and no picture is sent to a model. Answers cite controls as `U1`, `U2` and so on. Password fields are listed without their contents. Jarvis does not read windows that are protected from capture. If the model does not answer, the visible controls are listed instead.

Jarvis uses the picture instead, with Windows OCR and then the vision model if one is loaded, in these cases:

- The app draws its own content and reports few or no controls, as many games, drawing apps and video players do.
- You capture a whole monitor.
- You ask about appearance, such as colors, images or layout, and the loaded model supports images. A text-only model answers from the controls and notes that appearance was not checked.
- You pass `--ocr-only`.

Without a vision model, the picture route lists the text that OCR finds and does not answer the question.

Click the camera icon next to the message box and choose a window or monitor. With the Jarvis window focused, **Ctrl+Alt+Shift+S** captures the window behind it. Text in the message box is used as the question. Jarvis hides its own window for a moment while it takes the picture. These answers are not saved in the chat history. The commands below can also capture part of a window or monitor.

Leave out `--crop` for an overview. For a native-resolution crop, give `x y width height` in physical pixels relative to the selected window or monitor's top-left corner. The answer cites regions in absolute desktop pixels, where monitors to the left or above can have negative coordinates. A picture of a window requires the requested pixels to be onscreen and unobstructed. Reading its controls does not. Monitor capture shows the composed desktop on that display.

```powershell
py -3.11 -m jarvis screenshot-targets
py -3.11 -m jarvis screenshot "What is the exact button label?" --monitor 1 --crop 200 100 600 350 --ocr-only
py -3.11 -m jarvis screenshot "Review this layout" --window 0x104F2
py -3.11 -m jarvis ask 1 --text "/screenshot Review the foreground window"
py -3.11 -m jarvis screenshot-events
```

Use a window handle returned by `screenshot-targets`. The `ask` form captures the foreground window, which may be the terminal itself. `--ocr-only` uses a Windows OCR language from your profile. Picture answers use `O` references for OCR lines and `R1`–`R9` for visual regions. The local event log records the outcome, time, capture mode, and whether the controls (`uia`), OCR, vision, or both OCR and vision contributed. Only `--audit` writes the image and answer to `.jarvis/screen-audits`.

When the window has a vision model loaded with its projector on `cpu` or `gpu`, screenshots taken in the window use that model and need no further setup.

For layout analysis from the command line, close the window, provision the verified Unsloth IQ4_XS text GGUF and F16 projector, then start the shared local llama.cpp server. The CPU projector is the default starting profile. The pair requires about 6.1 GB of model downloads in addition to the runtime.

```powershell
py -3.11 -m pip install -r requirements.txt
& .\scripts\setup-runtime.ps1 -Vision
py -3.11 -m jarvis vision-serve
```

Run the comparison with the text or vision server stopped and leave the apps you normally use open. The comparison starts each profile separately and displays a synthetic window briefly for MSS capture. It records the text and visual fixture verdicts, before and peak VRAM, process memory, observed placement, latency, and any OOM signal. Use `--capture-mode monitor --monitor 2` to exercise a second display, or `--capture-mode fixture` to feed synthetic pixels directly while diagnosing inference.

```powershell
py -3.11 -m jarvis vision-bench --out .jarvis/vision-comparison.jsonl --desktop-load "Browser and editor open"
```

## Voice

Press **Ctrl+Shift+F9** or click the microphone next to the message box to start recording. Press it again to send. The floating bar shows when Jarvis is listening, and its **✕** cancels the turn or stops speech. The finished turn appears in the open conversation. The shortcut works while the Jarvis window has focus, and the tray menu can start a recording from anywhere. The bar can also mute spoken answers and say the last one again.

The speaker button next to the microphone opens the voice settings. The chosen microphone and speaker are remembered and take the place of `input_device` and `output_device` below. Voice stops when Windows goes to sleep and is ready again after it wakes.

Voice uses the configured local Qwen server, faster-whisper `small.en` on CPU in INT8, and Kokoro ONNX on CPU. The first spoken turn loads the local speech models. Set `provider = "off"` under `[search]` to keep spoken requests local. Microphone PCM stays in memory. Normal successful answers use the existing local objective history.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small.en', local_dir='.jarvis/voice-models/small.en')"
~~~

Download `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [Kokoro model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) into `.jarvis/voice-models/`. Start the configured Qwen server before trying voice.

Optional settings go in `jarvis.local.toml`. WASAPI defaults are used when available. Use `.\.venv\Scripts\python.exe -m sounddevice` to look up input and output device numbers.

~~~toml
[voice]
cpu_threads = 4
kokoro_voice = "af_heart"
ptt_vad = false
wake_threshold = 0.65
barge_in = true
quick_commands = true
# input_device = 12
# output_device = 10
# whisper_model = "D:/models/whisper/small.en"
# kokoro_model = "D:/models/kokoro/kokoro-v1.0.onnx"
# kokoro_voices = "D:/models/kokoro/voices-v1.0.bin"
~~~

Set `ptt_vad = true` to filter recordings with Silero.

#### Talk over an answer

Start talking while Jarvis speaks and it stops, then treats what you say as the next request. Say "stop" or "never mind" to end the answer and ask nothing. The microphone is open while an answer plays, and closes when it ends. Set `barge_in = false` to keep it closed. Detection uses the Silero model that comes with faster-whisper, so it needs no extra download.

A request that interrupts an answer follows the same limits as "Hey Jarvis": it searches nothing, runs no tools and asks before it opens an app or changes a window, because the microphone may have heard the speakers rather than you. Words that repeat what Jarvis was just saying are ignored, however few. To answer a question in its own words, wait for it to finish or use push to talk.

A headset works best. Jarvis has no echo cancellation. On open speakers it compares the microphone with its own volume, and pauses for about a second the first time it hears itself. With loud speakers, speak up or use the **✕**, since a short "stop" may go unheard. An answer played with **say the last one again** is stopped with the buttons only.

#### Quick commands

Simple spoken requests are answered directly, without the language model, so they also work while it is not running:

- **Lookups:** the time and the date.
- **Status:** battery, memory, processor, graphics memory, the whole computer, and whether the language model is running.
- **Apps and windows:** "open calculator", "switch to calendar", "minimize this window", "maximize calendar", "restore this window" and "show me the desktop".

These work with push to talk, "Hey Jarvis" and when you interrupt an answer. After "Hey Jarvis" or an interruption, opening an app or changing a window waits for you to press **Approve & Run** in the Jarvis window, because the microphone may have heard someone else. It is dropped after a minute without an answer. Push to talk runs it at once. In [plan mode](#plan-mode), only lookups and status work. Apps are found by their full Start menu name, with or without a well-known maker in front. Jarvis does not close windows by voice. Typed messages are not affected.

Only phrases Jarvis knows run this way, such as "is my battery low" or "make this window bigger". Any other wording goes to the language model. Set `quick_commands = false` to send every request to the model.

#### Hey Jarvis

Turn on **Listen for "Hey Jarvis"** in the voice settings to start a request by saying the phrase. The microphone stays open while it is on, and it is off each time Jarvis starts. Detection runs on your computer. When Jarvis hears it, the [quick overlay](#quick-overlay) opens without taking the keyboard focus and sends your selected text, recent clipboard text or active window with the request. Click an item while you speak to leave it out. These requests go to the open chat. They can answer questions and run [quick commands](#quick-commands). For a web search or a tool action, use push to talk. It needs two more downloads:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-wake.txt
.\.venv\Scripts\python.exe -c "from openwakeword.utils import download_models; download_models(['hey_jarvis'], '.jarvis/voice-models/wake')"
~~~

Like the other speech models, these are kept in `.jarvis`, so they survive an upgrade or a new `.venv`. Models that an earlier version downloaded into `.venv` are copied there the next time you turn the phrase on.

Say "Hey Jarvis", pause briefly, then ask. Jarvis does not listen for the phrase during an answer, or a replay of one, or for about a second after it. To speak during an answer, just [talk over it](#talk-over-an-answer). Raise `wake_threshold` if it starts by mistake, or lower it if it misses you. The pretrained [openWakeWord models have a separate licence](https://github.com/dscripka/openWakeWord#license) from the code.

### Antigravity handoff

Start with [fixtures/spec.json](../fixtures/spec.json) or print the input schema with `jarvis spec schema`. Set the objective, target ref, requirements, edit scope, acceptance checks and expected output. List only the project-relative inputs you approve for review. Then run the CLI.

~~~powershell
.\.venv\Scripts\python.exe -m jarvis spec export fixtures/spec.json
.\.venv\Scripts\python.exe -m jarvis spec verify docs/specs/<job-id>
~~~

Each export writes `docs/specs/<job-id>/spec.md` and `manifest.json` together under the selected project configuration directory. The manifest records the project, target ref, allowed edits, acceptance checks, input digests and a **prepared** state. `verify` checks the Markdown against the manifest and detects changed input files. Review the bundle before taking it into Antigravity manually.

## Project knowledge, memory and outreach

### Knowledge panel

After the one-time dependency install, double-click **Jarvis.pyw** in File Explorer and open **Knowledge**. Click **Add knowledge folder** (the plus icon), select a folder on a local drive, and use the search box to find cited passages. The panel shows the selected folder, indexed document count, last successful sync and any file issues. **Sync folders** reconciles immediately on demand. The panel uses the active `local.project` and defaults to `jarvis.local.toml` when present.

Jarvis remembers the folder per project in the local state database. A folder chosen in the panel takes precedence over the TOML fallback below. Search uses the last indexed folder until the new folder has been scanned and published. Each project has independent FTS5 search results and BM25 statistics.

The main app watches every indexed folder while it is open. It syncs shortly after startup and a few seconds after edits settle, and it waits while Jarvis is answering. Canceling a sync pauses automatic syncing until you next sync, add or remove a folder. A folder that is unavailable syncs again when it returns. Jarvis hashes files to skip parsing unchanged bytes. Index publication is atomic, and desktop sync and CLI sync for a project serialize across processes. Locked files keep their last indexed passages until a later sync can read them. An unavailable folder retains the previous snapshot. Format errors appear per file while readable documents continue to index. The indexed document count includes files with searchable passages.

The desktop app can index several folders at once. Adding or removing one keeps the passages and vectors of unchanged files in the others. Prose passages are embedded on the CPU after the text index is saved. A canceled or interrupted sync keeps its finished vectors, and the next sync embeds the rest. Removing the last folder also returns the index's disk space.

`.jarvis/jarvis.sqlite3` can be copied to another computer or kept across a change of chat model: nothing in it depends on the chat model. Vectors depend on the embedding model, so the database records that model's name and vector size with each vector store: document passages, saved facts and entity names. When Jarvis opens a store with another embedding model, it deletes that store's vectors and embeds again: passages at the next sync, facts at the next lookup and names at the next merge check. Until then, document and fact searches use full-text matching alone. Vectors saved before Jarvis recorded the model are taken to be from `BAAI/bge-small-en-v1.5`, the only model it used then.

Source code is split at functions, classes and other definitions, and each passage carries the name of the code it belongs to. Code gets no vectors. Jarvis searches its indexed lines for the words of the query, including words inside identifiers, and returns the matching line ranges. The first sync after an upgrade removes code vectors stored earlier. HTML pages are indexed by their visible text and inline scripts. A single file fills at most half of the search results while other files also match, with a minimum of two places.

Semantic search covers documents and HTML pages. It uses the BGE-small weights, which download once to `%LOCALAPPDATA%\JarvisRuntime\fastembed`. Set `FASTEMBED_CACHE_PATH` to keep them elsewhere. Text search still works without them.

Indexing skips dependency, build, `vendor`, `backup` and `backups` folders, Python virtual environments under any name, and hidden folders other than `.github`. JSON, CSV, XML and YAML files over 64 KiB are listed as skipped data files. The rules are the constants at the top of `jarvis/knowledge.py`.

| Source | Citation |
| --- | --- |
| UTF-8 Markdown and plain text | Section and inclusive line range |
| PDF | Page number, counted from the first page |
| Word `.docx` | Heading and main-body paragraph number, or heading and table row |

A PDF with scanned pages shows an OCR issue in Knowledge, and any readable pages remain searchable. Save legacy `.doc` files as `.docx`. Jarvis reads local text and skips linked filesystem entries. Extraction limits include 1 MiB per text or source file, 64 KiB per structured data file, 25 MiB per PDF or Word file, 300 PDF pages and bounded decompressed streams and XML. Ingestion reads text without running macros or opening embedded links.

### Configuration and CLI recovery

Set `local.project` and optionally configure a local source directory as a fallback. Relative paths use the configuration directory. `knowledge sync` reconciles the same project and folder used by the desktop. Both CLI and desktop evidence include a path, citation location and content hash.

```toml
[knowledge]
source_root = "knowledge"
```

```powershell
py -3.11 -X utf8 -m jarvis knowledge sync
py -3.11 -X utf8 -m jarvis knowledge search "facial expression outline"
py -3.11 -X utf8 -m jarvis ask 1 --text "What does the pilot cover?" --evidence-query "facial expression outline"
```

### Decisions by the main model

Fixed rules settle most messages at once. For three things the rules cannot settle, Jarvis asks the running model one multiple-choice question and reads how likely it finds each option:

- In **Auto**, whether a message that no rule recognizes needs **Deep** thinking.
- Whether such a message should be answered from your documents. This is asked only when a document in Knowledge matches.
- Whether a suggested fact contradicts a saved one. The result is shown with the suggestion for you to review.

Each question takes about a third of a second. If the model is stopped, takes longer than five seconds or gives no clear answer, the rules decide. The Ollama backend does not answer these questions. Turn them off with `routing = false` or `memory_conflicts = false` under `[decisions]` in `jarvis.toml`.

The cutoffs were set for MiniCPM5-15B-A2.5B at Q4_K_M. On 58 test examples that were not used to set them, the model found all 26 that should be acted on and raised no false alarms. On an earlier set of 94 examples it found all 38 and raised 3 false alarms out of 56. Another model may need other cutoffs. Run `python -m tests.evals.decisions_eval` with the model server running to check, and change them in `jarvis/decisions.py`.

### Memory and outreach

To nominate durable facts, add a `memory` map to an objective state patch. For example, `{"memory":{"product.name":"Examplia"}}`. The third completion queues a job for the closed generation. `memory run` processes it explicitly, and the next model-backed text or draft request also drains pending jobs. Different values staged for the same key surface as a conflict until resolved. `memory set KEY VALUE --source NOTE` applies an explicit revision immediately. `memory list --history` exposes each fact's source and past values, each with `valid_from` and the derived `valid_until`. `memory forget KEY --source NOTE` suppresses recall while keeping the audit history. Rows are never edited: a fact holds from its `valid_from` until the next row for the same key, and forgetting adds a row with no value. Add `--since YYYY-MM-DD` to `set` or `forget` to backdate it, for example a move last March, and `--entity NAME` to say who or what the fact is about, by name or entity ID, when the first part of the key does not. `memory list --as-of YYYY-MM-DD` shows the facts as they stood at the end of that day. An explicit fact outranks sprint facts, and a later sprint's facts replace an earlier sprint's.

The desktop app can also suggest facts. After a chat turn ends, a background pass reads the turn and proposes up to three facts. It returns nothing for most turns. The main model writes the suggestions at temperature 0 with a JSON schema, and then [checks each one](#decisions-by-the-main-model) against up to five similar saved facts. The pass is skipped for short or pleasantry-only messages and for turns that only ran a tool. A new message cancels it, so it never delays a reply.

A suggestion must quote the user's own words. Names, numbers, addresses and links in it must appear in the user's message. For turns that read web pages, emails, documents, tool results or attachments, and for later turns in the same chat, the extractor sees only the user's message. A suggestion that repeats a known fact, a pending one or one you dismissed is dropped. One that changes a known fact is shown as a replacement of the old value. A saved fact under another key that the suggestion may contradict is shown with it: one with the same last key part, such as `user.name` for `profile.name`, or one the main model says it contradicts. At most 12 suggestions wait at once, and unreviewed ones expire after 14 days.

**Who a fact is about.** Each fact is linked to an entity: a person, organization, project or other thing. Every project starts with you (the names `user`, `me` and `you`), each project (its name, and `project` for the current one), and each organization and contact in the outreach ledger, with its domain or email and its name. Imported ledger rows link to their entity, matched by domain or email. The first part of a fact's key names its subject, so `user.name` is about you and `acme_corp.ceo` about whoever is called Acme Corp; case, spacing and `_` are ignored. A name that matches no entity exactly becomes a new one. Jarvis then compares it with the names it knows, using the CPU embedding model that Knowledge uses, and suggests a merge with any entity whose name is at least 75% similar. It never merges on its own. Emails and domains are matched only exactly, and a contact is never suggested as an organization or project. Suggestions appear under **Same as?** in the **Memory** panel: **Merge** joins the new name to the entity, so its facts and any later fact under that name belong to it, and **Keep apart** dismisses the pair for good. Merging keeps the saved rows as they were. `memory entities` lists entities and their names, `memory merges` checks new names and lists the suggestions, and `memory merge ID` or `memory keep-apart ID` decides one. A ledger name that another entity already has, such as two organizations both called Birchwood, is also suggested rather than joined. Databases from before entities are linked on start, and a fact's old free-text entity note becomes an entity of that name.

**Add a fact** in the **Memory** panel saves one by hand, and each saved fact can be edited or forgotten there. These changes apply from your next message.

**How facts reach a prompt.** Jarvis looks saved facts up for each message rather than sending them all. Two tables in the local database hold the facts true right now, each as its entity, key and value: a full-text index and a vector index filled by the CPU embedding model that Knowledge uses. Before each lookup Jarvis brings them up to date, so a replaced or forgotten fact, a key in conflict and a fact that is not true yet are never ranked. The full-text and vector rankings are merged as document search merges them, and the eight best matches are kept. Full-text search matches word forms, so "live" finds "lives". A vector match counts within a cosine distance of 0.42, wider than for documents, because a fact is only a few words. Facts whose key names a preference, tone, style or constraint, such as `preference.reply_style`, apply to every reply, so they are always sent, ahead of the matches. They go in their own labeled message after your message, holding each fact's key, value and what it is about, so the start of the prompt stays the same and the server can reuse it. They share the system part of the context budget with the objective record: the record is sure of half of it, and the facts, best match first, get what the record leaves. A fact that does not fit is left out whole. Without the embedding model, the lookup uses full-text search alone.

**Where a fact came from.** Each saved fact and each suggestion points to one episode in the local database: a chat turn, an email, a file or your own edit. An episode keeps the turn ID, Fastmail message ID, file path or your note, a SHA-256 hash of the content when Jarvis read it, and when that was. **Why?** on a saved fact in the **Memory** panel shows the source: for a chat turn, the quoted words and the whole message, with **Open chat**; for a file, its path, with **Open file**; for your own edit, your note; and for a fact staged on an objective, that objective. It also says when the message or file has changed since, or no longer exists. Jarvis does not fetch an email to check it. `memory why KEY` prints the same as JSON, and `--as-of YYYY-MM-DD` shows the source of the fact as it stood then. Suggestions come only from chat turns, so no fact points to an email or a file yet. Deleting a chat keeps its facts, but **Why?** then says the message no longer exists. Databases from before episodes are moved on start: a suggestion is matched to the turn of its chat that holds its quote, and other facts keep their old note.

Review suggestions in the **Memory** panel. **Approve** saves the fact as an explicit revision, **Edit** lets you change it first, and **Dismiss** discards it. An approved fact applies from your next message. Set `suggestions = false` under `[memory]` in `jarvis.toml` to turn suggestions off.

`outreach import` accepts JSON with `organizations`, `contacts` and `events` arrays. Use the synthetic JSON under `fixtures/outreach` for field examples. Contacts dedupe by normalized email and organizations by normalized domain. Supply a stable `event_key` for each historical event. Identical event replays are idempotent and an incompatible reuse aborts the batch. Status follows the latest dated event and same-day ties follow insertion order. An opt-out remains in force. A new contact at an organization with prior outreach is flagged before a draft is generated. Personal mailbox domains such as `gmail.com` are not treated as one organization. For a known contact, `outreach lookup` lists saved [outreach drafts](#who-can-get-a-draft) under `drafts`, apart from the events in `history`.

```powershell
py -3.11 -X utf8 -m jarvis memory set product.name Examplia --source "Founder confirmed current name"
py -3.11 -X utf8 -m jarvis memory set outreach.constraints "Share the exercise outline. Avoid a call request." --source "Current reply brief"
py -3.11 -X utf8 -m jarvis task start "Reply to the tutoring coordinator" --role '@marketing'
py -3.11 -X utf8 -m jarvis outreach lookup mira@alderbridge.example
py -3.11 -X utf8 -m jarvis outreach draft 1 mira@alderbridge.example --query "Examplia head model facial expression ten-minute activity exercise outline"
```

Use the actual objective ID in place of `1`. The draft command requires a local model server and an eligible ledger entry. It rebuilds its prompt from current sources with tools disabled. Output includes a subject, body and citation map. Add `--copy` to print just the subject and body. `outreach.max_words` and `outreach.allow_links` are enforced on generated copy. The default is 140 body words with links disabled. Other explicit preferences are supplied to the model as instructions with provenance. Drafts are printed locally. Add `--save-draft` to save one to Fastmail, which also records it in the ledger.

Run the full synthetic lifecycle without model weights with `py -3.11 -X utf8 -m tests.outreach_workflow --out .jarvis/outreach-workflow.json`.

### Behavior-only LoRA training (Tier B Sleep Cycle)

Offline LoRA fine-tuning adapts tone, formatting, draft edits, and tool-call schema compliance only. Factual memory assertions, credentials, local paths, and tainted external content (email, web pages, external files, MCP payloads, browser snapshots) are excluded before export.

**Prerequisites for live GPU training (once 32 GB RAM is installed):**
- At least 30 GiB total system RAM (`[lora] min_ram_gib = 30` in `jarvis.toml`) and AC power (`[lora] require_ac = true`).
- Optional offline training dependencies installed in the Python environment used for training: `unsloth`, `datasets`, and `trl` (alongside CUDA-enabled `torch` and `gguf`). These are intentionally omitted from the default desktop runtime.

**Commands:**

```powershell
# Export a sanitized behavior-only dataset and manifest under <state_dir>/lora/datasets/
.\.venv\Scripts\python.exe -X utf8 -m jarvis lora export-dataset

# Verify hardware/power gates, dataset export, and training plan without launching training
.\.venv\Scripts\python.exe -X utf8 -m jarvis lora train --dry-run

# Run offline Unsloth direct-GGUF LoRA training (stops llama-server to free VRAM, exports Q8_0 .gguf,
# registers as candidate, runs smoke eval, and promotes to active only if checks pass)
.\.venv\Scripts\python.exe -X utf8 scripts\train_lora.py

# Inspect or manage versioned adapters
.\.venv\Scripts\python.exe -X utf8 -m jarvis lora list
.\.venv\Scripts\python.exe -X utf8 -m jarvis lora rollback
```

Set `enabled = true` under `[lora]` in `jarvis.toml` to load the active matching adapter on `llama-server` startup.
