"""Run the normal CLI against both local synthetic HTTP protocols."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.fixture_server import fixture_server


ROOT = Path(__file__).resolve().parents[1]


def invoke(config, *args):
    result = subprocess.run([sys.executable, "-X", "utf8", "-m", "jarvis", "--config", str(config), *args],
                            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=45)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def fixture_config(folder, url):
    text = (ROOT / "jarvis.toml").read_text(encoding="utf-8")
    for port in (8080, 11434):
        text = text.replace(f"http://127.0.0.1:{port}", url)
    text = text.replace('fixtures_dir = "fixtures"', f'fixtures_dir = "{(ROOT / "fixtures").as_posix()}"')
    # Without a key this provider stops before the network, so fixture runs stay offline.
    text = text.replace('provider = "auto"', 'provider = "brave"')
    # The search privacy check downloads its model, and decisions by the main model would add requests that the
    # fixture server cannot answer.
    for setting in ("privacy_check", "routing", "memory_conflicts"):
        text = text.replace(f"{setting} = true", f"{setting} = false")
    config = Path(folder) / "jarvis.toml"
    config.write_text(text, encoding="utf-8")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demo-out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.demo_out.exists():
        parser.error("Use new output paths for the fixture baseline.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.demo_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, fixture_server() as server:
        config = fixture_config(folder, f"http://127.0.0.1:{server.server_port}")
        scratch = Path(folder) / "unlabeled.jsonl"
        demos = []
        for backend in ("llama", "ollama"):
            result = json.loads(invoke(config, "--backend", backend, "probe"))
            print(f"{backend} fixture probe: {result['status']}")
            demos.append(f"=== {backend} synthetic HTTP fixture ===\n" + invoke(config, "--backend", backend, "demo"))
            invoke(config, "--backend", backend, "bench", "--out", str(scratch), "--repeats", "3")
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            for line in scratch.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                row["observed_on"] = "synthetic_http_fixture"
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        args.demo_out.write_text("\n".join(demos), encoding="utf-8")
        print(f"Fixture-only results written to {args.out}")


if __name__ == "__main__":
    main()
