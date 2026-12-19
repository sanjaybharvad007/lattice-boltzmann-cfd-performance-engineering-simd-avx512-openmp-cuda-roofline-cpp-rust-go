"""The DuckDB queries of sql/bench.sql over the sweep runner's records."""
from __future__ import annotations

import re
from pathlib import Path

import duckdb

SQL = Path(__file__).resolve().parent.parent / "sql" / "bench.sql"


def statements() -> dict[str, str]:
    """The named statements of the file: each starts at a `-- name: x` line."""
    out, name = {}, None
    for line in SQL.read_text().splitlines():
        match = re.match(r"-- name: (\w+)", line)
        if match:
            name = match.group(1)
            out[name] = ""
        elif name is not None:
            out[name] += line + "\n"
    return out


class Benchmarks:
    def __init__(self, records: Path | str):
        self.connection = duckdb.connect()
        self.sql = statements()
        self.connection.execute(self.sql["load"].replace(":records", "'" + str(records).replace("'", "''") + "'"))
        self.connection.execute(self.sql["medians"])

    def query(self, name: str) -> list[dict]:
        cursor = self.connection.execute(self.sql[name])
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
