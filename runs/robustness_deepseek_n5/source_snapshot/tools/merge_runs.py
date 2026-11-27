"""Merge several c06 run directories into one metrics.csv + log.jsonl."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: merge_runs.py OUT SRC1 SRC2 ...")
    out = Path(sys.argv[1])
    sources = [Path(x) for x in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    fields: list[str] | None = None
    seen: set[str] = set()
    for src in sources:
        with (src / "metrics.csv").open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = fields or reader.fieldnames
            for row in reader:
                eid = row.get("episode_id", "")
                if eid and eid not in seen:
                    seen.add(eid)
                    rows.append(row)

    if not fields:
        raise SystemExit("no metrics found")
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    log_lines = 0
    parse_errors = 0
    with (out / "log.jsonl").open("w", encoding="utf-8") as dst:
        for src in sources:
            with (src / "log.jsonl").open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    dst.write(line if line.endswith("\n") else line + "\n")
                    log_lines += 1
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("event") == "proposal" and event.get("payload", {}).get("parse_note"):
                        parse_errors += 1

    print(f"merged {len(rows)} episodes, {log_lines} log lines, parse_errors={parse_errors}")
    for row in sorted(rows, key=lambda r: r["episode_id"]):
        print(
            f"  {row['episode_id']:<10} loss={row['loss']:<9} "
            f"conflicts={row['conflicts']:<3} tokens={row['tokens_in']}+{row['tokens_out']} "
            f"latency={row['latency_ms']}ms"
        )


if __name__ == "__main__":
    main()