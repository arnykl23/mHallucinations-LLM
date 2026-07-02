"""Run the queries in queries.sql against mfava.db and dump the results as a
Markdown report (artifacts/results/analysis_report.md, also printed to stdout).
"""

import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import ARTIFACTS, RESULTS, ANALYSIS

QUERIES_SQL = Path(__file__).resolve().parent / "queries.sql"
DB_PATH = ANALYSIS / "mfava.db"
MARKER = re.compile(r'^--\s*@query:\s*(.+?)\s*$', re.MULTILINE)


def parse_queries(text):
    """Split the .sql file on '-- @query: <title>' into (title, sql) pairs."""
    parts = MARKER.split(text)
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1]
        sql = "\n".join(
            ln for ln in body.splitlines() if not ln.strip().startswith("--")
        ).strip()
        if sql:
            yield title, sql


def md_table(columns, rows):
    if not rows:
        return "_(no rows)_\n"
    widths = [len(c) for c in columns]
    str_rows = [["" if v is None else str(v) for v in r] for r in rows]
    for r in str_rows:
        widths = [max(w, len(v)) for w, v in zip(widths, r)]
    def line(cells):
        return "| " + " | ".join(v.ljust(w) for v, w in zip(cells, widths)) + " |"
    out = [line(columns), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out += [line(r) for r in str_rows]
    return "\n".join(out) + "\n"


def main():
    if not DB_PATH.exists():
        sys.exit(f"DB not found: {DB_PATH}\nRun scripts/analysis/build_db.py first.")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    queries = list(parse_queries(QUERIES_SQL.read_text()))

    blocks = ["# mHallucinations - SQL analysis report",
              "",
              f"Source: `{DB_PATH.relative_to(ARTIFACTS.parent)}` · "
              f"{len(queries)} queries from `scripts/analysis/queries.sql`.",
              ""]
    for title, sql in queries:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = [tuple(r) for r in cur.fetchall()]
        blocks += [f"## {title}", "", md_table(cols, rows), ""]
    conn.close()

    report = "\n".join(blocks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / "analysis_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
