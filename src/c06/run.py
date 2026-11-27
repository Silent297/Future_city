"""CLI entry point: ``python -m c06.run ...`` (spec §8)."""
from __future__ import annotations

import sys

from .runner import main

if __name__ == "__main__":
    sys.exit(main())