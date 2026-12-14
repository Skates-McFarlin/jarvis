# Jarvis on Windows

## Install

Follow the [README](../README.md#install). The installer creates a private Python environment in `.venv`, installs the pinned packages and adds a Start menu shortcut. Add `--desktop-shortcut` for a desktop icon, or `--voice` for the speech packages.

Closing the window keeps Jarvis in the notification area. Quit from the tray icon's menu.

## Upgrade

1. Quit Jarvis from the tray.
2. Run `git pull`, or extract the new ZIP over the existing folder. Keep the `.jarvis` folder and `jarvis.local.toml`, which hold your conversations and settings.
3. Run the installer again:

   ```powershell
   py -3.11 .\scripts\install-desktop.py
   ```

   This also refreshes the shortcuts, so a pinned Jarvis and the open window share one taskbar button and icon. Add `--desktop-shortcut` again if you use the desktop icon. If an old pin still shows a separate button, unpin it and pin the open window.

The window remembers its size, position and side panel widths in `.jarvis\window-layout.json`. Drag the edge of either side panel to resize it. Delete that file to go back to the default layout.

## Models

Jarvis starts the model server itself when llama.cpp is installed and the selected model is downloaded. Models are stored in the `JarvisModels` folder in your user folder. Models you already have in [Jan](https://jan.ai) are found too.

The model picker downloads a fixed version of each model and checks its size and SHA-256 before using it. An interrupted download resumes when you try again, and a file that fails the check is deleted. Downloads connect directly, not through a proxy, and only to public HTTPS addresses.

`scripts\setup-runtime.ps1` without `-RuntimeOnly` also downloads two verified Qwen 3.5 9B files, about 11 GB in total. With `-Vision` it downloads one of them and its image file.

## Common problems

| Problem | What to try |
| --- | --- |
| PowerShell will not run the setup script | Use the `powershell -ExecutionPolicy Bypass -File` command from the README. It applies to that one run. |
| A model stays unavailable | Open the model picker and check that it finished downloading, then select it again. If Jarvis says a file already exists but is not the published one, move that file out of `JarvisModels` and download again. |
| MiniCPM5 does not start | It needs llama.cpp b12847 or later. Run the runtime setup command from the README again, then restart Jarvis. |
| The model runs out of memory | Pick a smaller model, close other apps that use the graphics card, or lower the context length in **Diagnostics**. If memory runs out during a reply, Jarvis may reload the model with half the context. That lasts until you load a model again. |
| A document is missing from Knowledge | The Docs list shows each file's status. Scanned PDFs need text recognition first, and old `.doc` files need saving as `.docx`. |
| Web search says no search was sent | The model behind the search privacy check could not be downloaded. Connect to the internet and try again, or [turn the check off](Reference.md#search-privacy-check). |
| Search finds only exact words | The search model may not have downloaded. Connect to the internet and sync the folder again. |
