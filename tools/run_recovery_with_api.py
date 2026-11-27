"""Credential adapter for the independent recovery protocol; does not alter old launcher."""
import os
from pathlib import Path
import subprocess
import sys

from run_with_api import load_config


def main():
    base,key=load_config(); env=os.environ.copy()
    env.update(C06_API_BASE=base,C06_API_KEY=key,C06_MODEL='deepseek-v4.1-flash-1017',C06_TEMPERATURE='0',
               C06_MAX_TOKENS='3000',C06_TIMEOUT='120',C06_RETRIES='3',C06_THINKING='disabled')
    return subprocess.run([sys.executable,'-m','c06.recovery',*sys.argv[1:]],cwd=Path(__file__).resolve().parents[1],env=env).returncode


if __name__=='__main__': raise SystemExit(main())
