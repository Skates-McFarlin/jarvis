# Jarvis

A private AI assistant for Windows that runs on your own PC. Chat with local models, ask questions about your own files and code, talk to it, and review every change before it happens.

Jarvis is a native desktop app written in Python and Qt. It runs models through [llama.cpp](https://github.com/ggml-org/llama.cpp) or [Ollama](https://ollama.com), so your conversations and documents stay on your machine and there is no subscription.

## What it does

- **Chat with local models.** Switch between models in the app and download new ones from the model picker. Jarvis picks settings that fit your graphics card and memory.
- **Answer from your files.** Add folders of documents or code. Jarvis searches by meaning and by keyword, cites the file and lines it used, and re-indexes when you edit.
- **Remember what matters.** Durable project facts keep their source and history. Conflicting facts are flagged for you to resolve.
- **Ask from any app.** Press Ctrl+Alt+J and a small overlay opens with your selected text, the clipboard or the active window ready to ask about.
- **Work by voice.** Push to talk or say "Hey Jarvis", with speech recognition and speech output running locally. Talk over an answer to interrupt it.
- **Read your screen.** Ask about a window and Jarvis reads its buttons, fields and text directly from Windows, so any chat model can answer. Text recognition or a local vision model covers monitors and apps that draw their own content.
- **Ask before acting.** Code diffs, email drafts and CSV lists open in the **Artifacts** pane, where you can edit them or leave parts out before you approve. Tools are limited to folders you choose.
- **Unified local coding agent.** Run `python -m jarvis agent .` (or turn on **Code** under the message box) for an incremental coding harness with `Plan`, `Ask`, and `Auto-edit` modes, undo checkpoints, ripgrep search, AST symbol outlines, approval-gated shell commands, direct native MCP tool projection (stdio and Streamable HTTP), and live Chrome Dev Bridge + Vision inspection.
- **Plan first.** Press **Plan** to keep Jarvis read-only until you approve its steps. Code edits are complete only when the project's tests and linter pass, and email batches only when every row has a valid draft.
- **Pick up where it stopped.** Replies, email batches, code edits and approvals are saved step by step, so a crash or restart does not lose finished work. Scheduled jobs such as a morning mail triage can run without the window.
- **Pick the right tool by itself.** Larger models decide when to search the web, look in your documents or mail, or check your PC, so "how much RAM do I have?" just works. Saving anything still needs your approval.
- **Tidy your files.** Ask Jarvis to find, read, move, rename or delete files in your folders. It shows the full list of changes and waits for your yes, deletes only to the Recycle Bin, and can undo the last moves and renames.
- **Open, switch and close apps.** "Open Spotify", "Switch to Notepad", "Close Chrome". Closing asks first, and apps can still ask you to save.
- **Search the web, if you want.** Cited sources, no account or API key needed. Paste a link and Jarvis reads that page. It can be turned off.
- **Find what you said before.** Ask about something from another chat, and Jarvis looks through your saved ones.
- **Build lists, one step at a time.** Find organisations on the web with their public contact addresses, list people from your mail, compare two lists, write an outreach email per row and save them as Fastmail drafts. Each step is its own message and saves a CSV in the drafts folder.
- **Do repetitive work in one go.** For a mail merge or a change to every row of a CSV, the model writes one script that runs in a sandbox. You approve the results before they are saved.
- **Teach it your way of working.** Save instructions as Markdown skills, or add an `AGENTS.md` or `CLAUDE.md` to a folder. Jarvis reads them only when a request needs them.

## Requirements

- Windows 10 or 11
- [Python 3.11](https://www.python.org/downloads/release/python-3119/) with the Python launcher
- An NVIDIA graphics card for the supplied setup script. Jarvis was built on a laptop with an 8 GB RTX 4060 and 16 GB of RAM. Other hardware can use Ollama.
- About 1 GB for the AI engine, plus the size of each model you download

## Install

1. Download this repository with **Code → Download ZIP** and extract it to a permanent folder, or clone it with Git.

2. In PowerShell, from that folder, install the app and its Start menu shortcut:

   ```powershell
   py -3.11 .\scripts\install-desktop.py
   ```

3. Install the AI engine. The script downloads a pinned llama.cpp build from GitHub and checks its SHA-256 hash:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\setup-runtime.ps1 -RuntimeOnly
   ```

4. Open **Jarvis** from the Start menu, click the model name next to the message box, and download a model. Select it when the download finishes.

To use Ollama instead of step 3, run `ollama pull qwen3.5:9b` and set `backend = "ollama"` in `jarvis.toml`.

### Choosing a model

| Model | Download | Good for |
| --- | --- | --- |
| Qwen 3.5 9B | 5.7 GB | A solid start with 8 GB of video memory |
| MiniCPM5 15B-A2.5B | 9.1 GB | The default. Text only. Shares the work between an 8 GB graphics card and RAM |

Models with image support also download a vision file of about 1 GB. The model picker shows each size and what is already downloaded.

## Use it

Type a message and press **Enter**. **Shift+Enter** starts a new line. While Jarvis is working, **Enter** redirects it after the current step and **Alt+Enter** sends your message when it is done.

| Shortcut | Action |
| --- | --- |
| Ctrl+Alt+J | Quick overlay, from any app. Press again to close |
| Ctrl+K | Command palette |
| Ctrl+N | New conversation |
| Ctrl+Shift+F9 | Start talking, then press again to send |
| Ctrl+Alt+Shift+S | Ask about the window behind Jarvis |

Point to a message to edit it, or to a reply to regenerate it. The old version is kept, and the arrows under the reply switch between versions.

The camera button lists the windows and monitors you can ask about. The speaker button has the microphone, speaker, mute and "Hey Jarvis" settings. To change code, press **Code** under the message box, choose a project folder and describe the change. Type `/` in the message box for commands such as `/undo`, and press Esc to stop a reply. See [Code mode](docs/Reference.md#code-mode).

To sort your chats, click the folder icon beside **New chat** and name a section. Then right-click a chat, or point to it and click its folder icon, to choose where it goes. Click a section's heading to fold it, and right-click the heading to rename, move or delete it. Deleting a section keeps its chats.

To delete a chat, point to it in the history list and click the bin icon. Deleted chats cannot be restored.

**Auto**, **Quick** and **Deep** set how much the model thinks before it answers. The icons on the right open Knowledge, Memory, Tasks, Artifacts, Coding agent and Diagnostics.

To ask about your own files, open **Knowledge** and add a folder. Jarvis reads Markdown, text, PDF, Word, HTML and most source code. It skips dependency folders, build output and large data files. The first folder also downloads a small search model.

### Optional features

- **Voice:** run `py -3.11 .\scripts\install-desktop.py --voice`, then add the speech models described in the [reference](docs/Reference.md#voice).
- **Brave web search:** web search works without a key through [Exa](https://exa.ai/mcp), and [Parallel](https://parallel.ai/blog/free-web-search-mcp) takes over when Exa fails or finds nothing. Both limit free use. To use Brave instead, run `.\.venv\Scripts\python.exe -m jarvis credentials set brave` and paste your key. To turn web search off, set `provider = "off"` under `[search]` in `jarvis.toml`.
- **Fastmail:** create a Fastmail API token with MCP access, run `.\.venv\Scripts\python.exe -m jarvis credentials set fastmail` and paste it. Then ask "Do I have any unread emails?", "Read my latest email from Alice" "Save this email to my Fastmail drafts" or "Search my sent folder and create a marketing exclusion list". Jarvis cannot send, move or delete mail. It can also [sort your unread mail on a schedule](docs/Reference.md#run-jobs-without-the-window) and have reply drafts waiting for your approval.

## Privacy and security

- Conversations, indexes and settings are stored in the `.jarvis` folder next to the app. Git ignores that folder.
- The model server listens only on your own computer. Each time Jarvis starts it, it gets a new random key, and it refuses web pages and programs that do not have that key. The key is stored encrypted for your Windows account, so a program running under your account could still read it.
- Jarvis connects to the internet to download models, for web search and list building, and to search mail, read mail and save drafts if you set up Fastmail. Building a list from the web opens each organisation's home page and one contact page, and follows its `robots.txt`. Web search sends your search terms to Exa, or to Brave if you set a key, and to a backup service (Exa or Parallel) when that search fails or finds nothing. It then opens the result pages. A [check on your computer](docs/Reference.md#search-privacy-check) stops most searches that look private, but it can miss some. Jarvis sends no analytics.
- Text from documents, web pages and tools is marked as untrusted, so the model is told to ignore instructions inside it. This lowers the risk of prompt injection but cannot remove it. After a chat reads web pages, email, files, the clipboard, an MCP source or your knowledge documents, Jarvis cannot save files or drafts, or change the clipboard, until you approve it. Read a diff or preview before you approve it.
- Web lookups and model picker downloads refuse private network addresses. Jarvis checks each model it downloads there against a pinned SHA-256. Answers never load remote images. Source links open scripts as text instead of running them.
- API keys are stored encrypted for your Windows account and used by a [separate credential process](docs/Reference.md#credentials). The model and its tools can ask that process for a few fixed actions but never receive a key. Other programs running under your Windows account could still decrypt them.
- After a chat reply, Jarvis may suggest up to three facts to remember, using the local model. Suggestions wait in the **Memory** panel until you approve, edit or dismiss them. Jarvis never saves one on its own, and an approved fact applies from your next message. Jarvis looks up the saved facts that match each message and adds only those to the prompt. Facts found only in emails, web pages, documents or tool results are not suggested. Each saved fact records where it came from, and **Why?** in the **Memory** panel shows that source, such as the message you wrote. Each fact is also linked to who or what it is about. When a new name may be someone Jarvis already knows, it only suggests a merge, and you decide. To turn suggestions off, set `suggestions = false` under `[memory]` in `jarvis.toml`.

The conversation database is not encrypted, so anyone with access to your Windows account can read it. While a run is unfinished, the database also holds its saved steps, which can include list rows, email summaries and reply drafts. They are removed when the run completes or you cancel it, and 30 days after a run failed.

To report a security problem, use **Security → Report a vulnerability** on this repository and leave the details out of public issues.

## Configuration

Copy `jarvis.toml` to `jarvis.local.toml` and edit the copy. Jarvis uses it when present, and Git ignores it.

Jarvis also has a full command line:

```powershell
.\.venv\Scripts\python.exe -m jarvis --help
```

## Documentation

- [Windows setup guide](docs/Windows-Desktop-Setup.md): installing, upgrading and fixing common problems
- [Reference](docs/Reference.md): commands, tools, web search, voice, knowledge and memory in detail

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install pytest -r requirements-voice.txt
.\.venv\Scripts\python.exe -m pytest
```

The suite uses fake model servers, so it needs no model or API key. It takes about four minutes.

| Folder | Contents |
| --- | --- |
| `jarvis/` | Core logic: turns, routing, knowledge, memory, tools and model management |
| `jarvis/qml/`, `jarvis/qml_bridge/` | The desktop window and the code behind it |
| `jarvis/ui/` | List models, Markdown rendering, theme colours and the tray icon used by the window |
| `tests/`, `fixtures/` | Tests and their made-up data |

Jarvis is a personal project and has been tested on one Windows 11 laptop. It is not affiliated with Marvel or any product of the same name.

## License

Jarvis is released under the [MIT License](LICENSE).

The packages and models it downloads keep their own licenses. Qt for Python (PySide6) is LGPL. The optional voice packages include `phonemizer-fork`, which is GPL. Check those terms before you distribute a build that bundles them.
