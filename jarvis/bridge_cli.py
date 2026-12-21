"""CLI commands for pairing and serving the Jarvis Chrome extension bridge."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .bridge_api import BridgeAuth, BridgeServer, bridge_port
from .config import Config
from .runtime import make_runtime
from .state import State
from .turns import Turns


def add_subparser(commands) -> None:
    bridge = commands.add_parser("bridge", help="Pair or serve the localhost Chrome extension bridge")
    sub = bridge.add_subparsers(dest="bridge_action", required=True)

    pair = sub.add_parser("pair", help="Show or rotate the DPAPI-protected Chrome pairing token")
    pair.add_argument("--extension-id", help="Lock bridge CORS/Origin checks to this 32-char Chrome extension ID")
    pair.add_argument("--rotate", action="store_true", help="Generate a new pairing token")

    serve = sub.add_parser("serve", help="Run the localhost Chrome bridge without opening the desktop window")
    serve.add_argument("--port", type=int, help="Override the configured localhost port")


def run(args, config: Config, backend: str) -> int:
    auth = BridgeAuth(config.state_dir)
    if args.bridge_action == "pair":
        data = auth.ensure(rotate=bool(args.rotate), extension_id=args.extension_id)
        port = bridge_port(config)
        print(json.dumps({
            "bridge_url": f"http://127.0.0.1:{port}",
            "token": data["token"],
            "paired_extension_ids": data["extension_ids"],
            "next_step": "Load extension/ unpacked in chrome://extensions, open Jarvis Side Panel -> Settings, and paste the token.",
        }, indent=2))
        return 0

    if args.bridge_action == "serve":
        state = State(Path(config.state_dir) / "jarvis.sqlite3", config.project)
        runtime = make_runtime(config, backend)
        turns = Turns(config, state, runtime)
        server = BridgeServer(config, state, lambda: turns, port=args.port, auth=auth)
        bound = server.start()
        print(f"Jarvis Chrome bridge listening on http://127.0.0.1:{bound} (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
        return 0
    return 1
