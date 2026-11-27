"""Launch c06.run with credentials from the local (git-ignored) api.txt.

The key is only injected into the child process environment; it is never
printed or written to a tracked file.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

C06_ROOT = Path(__file__).resolve().parents[1]
API_FILE = C06_ROOT.parent / "api.txt"


def load_config() -> tuple[str, str]:
    text = API_FILE.read_text(encoding="utf-8-sig", errors="replace").strip()
    idx = text.find("sk-")
    if idx <= 0:
        raise SystemExit("api.txt parse failed")
    base = text[:idx].strip().strip("\u200b\u200c\u200d\ufeff").rstrip("/")
    key = text[idx:].strip().strip("\u200b\u200c\u200d\ufeff")
    base = base.encode("ascii", "ignore").decode()
    key = key.encode("ascii", "ignore").decode()
    if not base.startswith("http") or not key:
        raise SystemExit("api.txt parse failed")
    return base, key


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--module", choices=["c06.run", "c06.mechanism", "c06.robustness", "c06.closedloop"], default="c06.run")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--thinking", choices=["provider-default", "enabled", "disabled"], default="provider-default")
    args, rest = parser.parse_known_args()

    base, key = load_config()
    env = os.environ.copy()
    env.update({
        "C06_API_BASE": base,
        "C06_API_KEY": key,
        "C06_MODEL": args.model,
        "C06_TEMPERATURE": "0",
        "C06_MAX_TOKENS": str(args.max_tokens),
        "C06_TIMEOUT": "120",
        "C06_RETRIES": "3",
        "C06_THINKING": "" if args.thinking == "provider-default" else args.thinking,
    })
    host = base.split("://", 1)[-1].split("/", 1)[0]
    print(f"model={args.model} base_host={host} max_tokens={args.max_tokens}", flush=True)
    cmd = [sys.executable, "-m", args.module, *rest]
    return subprocess.run(cmd, cwd=C06_ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
