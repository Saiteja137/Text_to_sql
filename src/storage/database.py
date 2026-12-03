from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from ..agents.contracts import SqlResultsPayload, SqlSourceMetadata, SqlValue
from ..config.sql_policy import COLLEGE_SQL_POLICY, SqlAccessPolicy
from .college_seed import seed_student_dataset
from .pool import get_readonly_pool

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL UNIQUE,
    office_location TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS employees (
    employee_id INTEGER PRIMARY KEY,
    employee_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    department_id INTEGER NOT NULL REFERENCES departments(department_id),
    salary REAL NOT NULL CHECK (salary >= 0),
    hire_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS students (
    student_id INTEGER PRIMARY KEY,
    student_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    program TEXT NOT NULL,
    enrollment_year INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS courses (
    course_id INTEGER PRIMARY KEY,
    course_name TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(department_id),
    credits INTEGER NOT NULL CHECK (credits > 0)
);

CREATE TABLE IF NOT EXISTS enrollments (
    enrollment_id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(student_id),
    course_id INTEGER NOT NULL REFERENCES courses(course_id),
    semester TEXT NOT NULL,
    grade TEXT,
    UNIQUE (student_id, course_id, semester)
);
"""

SEED_SQL = """
INSERT OR IGNORE INTO departments VALUES
    (1, 'Artificial Intelligence', 'Engineering Block A'),
    (2, 'Computer Science', 'Engineering Block B'),
    (3, 'Mathematics', 'Science Block 1'),
    (4, 'Business', 'Commerce Block'),
    (5, 'Student Services', 'Administration Block');

INSERT OR IGNORE INTO employees VALUES
    (1, 'Aarav Mehta', 'aarav.mehta@example.edu', 1, 128000, '2019-03-11'),
    (2, 'Maya Sharma', 'maya.sharma@example.edu', 1, 116000, '2020-07-06'),
    (3, 'Noah Patel', 'noah.patel@example.edu', 1, 104000, '2022-01-17'),
    (4, 'Emma Chen', 'emma.chen@example.edu', 2, 112000, '2018-09-10'),
    (5, 'Liam Garcia', 'liam.garcia@example.edu', 2, 97000, '2021-05-24'),
    (6, 'Sophia Brown', 'sophia.brown@example.edu', 3, 91000, '2017-08-14'),
    (7, 'Ethan Wilson', 'ethan.wilson@example.edu', 3, 86000, '2023-02-13'),
    (8, 'Olivia Davis', 'olivia.davis@example.edu', 4, 99000, '2020-10-19'),
    (9, 'Lucas Martin', 'lucas.martin@example.edu', 5, 72000, '2022-11-07'),
    (10, 'Isabella Lee', 'isabella.lee@example.edu', 2, 108000, '2019-06-03');

INSERT OR IGNORE INTO students (student_id, student_name, email, program, enrollment_year) VALUES
    (101, 'Amira Khan', 'amira.khan@example.edu', 'Artificial Intelligence', 2023),
    (102, 'Oliver Smith', 'oliver.smith@example.edu', 'Computer Science', 2022),
    (103, 'Priya Nair', 'priya.nair@example.edu', 'Mathematics', 2024),
    (104, 'Jack Taylor', 'jack.taylor@example.edu', 'Artificial Intelligence', 2021),
    (105, 'Zara Ali', 'zara.ali@example.edu', 'Business Analytics', 2023),
    (106, 'Leo Anderson', 'leo.anderson@example.edu', 'Computer Science', 2024),
    (107, 'Anaya Rao', 'anaya.rao@example.edu', 'Artificial Intelligence', 2022),
    (108, 'Mason Thomas', 'mason.thomas@example.edu', 'Mathematics', 2021),
    (109, 'Isha Gupta', 'isha.gupta@example.edu', 'Business Analytics', 2024),
    (110, 'James White', 'james.white@example.edu', 'Computer Science', 2023);

INSERT OR IGNORE INTO courses VALUES
    (201, 'Introduction to Machine Learning', 1, 4),
    (202, 'Natural Language Processing', 1, 3),
    (203, 'Database Systems', 2, 4),
    (204, 'Algorithms', 2, 4),
    (205, 'Applied Statistics', 3, 3),
    (206, 'Business Intelligence', 4, 3),
    (207, 'Discrete Mathematics', 3, 4),
    (208, 'Financial Analytics', 4, 3);

INSERT OR IGNORE INTO enrollments VALUES
    (1, 101, 201, 'Fall 2025', 'A'),
    (2, 101, 202, 'Fall 2025', 'A-'),
    (3, 102, 203, 'Fall 2025', 'B+'),
    (4, 102, 204, 'Fall 2025', 'A'),
    (5, 103, 205, 'Fall 2025', 'A'),
    (6, 104, 201, 'Fall 2025', 'B'),
    (7, 105, 206, 'Fall 2025', 'A-'),
    (8, 106, 203, 'Fall 2025', 'B'),
    (9, 107, 202, 'Fall 2025', 'A'),
    (10, 108, 205, 'Fall 2025', 'B+'),
    (11, 109, 206, 'Fall 2025', 'A'),
    (12, 110, 204, 'Fall 2025', 'B+');
"""


def initialize_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript("BEGIN IMMEDIATE;\n" + SCHEMA_SQL + SEED_SQL)
        seed_student_dataset(connection)


def _readonly_uri(path: Path) -> str:
    absolute_path = path.resolve()
    return f"file:{quote(str(absolute_path).replace(chr(92), '/'), safe='/:')}?mode=ro"


def connect_readonly(path: Path, timeout_seconds: float = 5.0) -> sqlite3.Connection:
    connection = sqlite3.connect(
        _readonly_uri(path),
        uri=True,
        timeout=timeout_seconds,
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute(f"PRAGMA busy_timeout = {max(1, int(timeout_seconds * 1000))}")
        if hasattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML") and hasattr(connection, "setconfig"):
            # Require single quotes for string data so a misspelled identifier is an error.
            connection.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
    except sqlite3.Error:
        connection.close()
        raise
    return connection


@dataclass(frozen=True)
class SchemaSnapshot:
    full: str
    prompt: str
    full_prompt: str


_SCHEMA_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE: OrderedDict[tuple, tuple[float, SchemaSnapshot]] = OrderedDict()
_SCHEMA_CACHE_MAX = 64


def invalidate_schema_cache() -> None:
    with _SCHEMA_CACHE_LOCK:
        _SCHEMA_CACHE.clear()


def _schema_name(name: str) -> str:
    return name if name.isidentifier() else '"' + name.replace('"', '""') + '"'


def schema_cache_identity(
    path: Path, timeout_seconds: float, policy: SqlAccessPolicy = COLLEGE_SQL_POLICY,
) -> str:
    """Identify the configured database and its current catalog without building a schema prompt."""
    with closing(connect_readonly(path, timeout_seconds)) as connection:
        deadline = time.monotonic() + timeout_seconds
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        definitions = connection.execute("""
            SELECT type, name, sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type, name
        """)
        catalog = repr((str(path.resolve()), policy, [tuple(row) for row in definitions]))
        return hashlib.sha256(catalog.encode()).hexdigest()


def approved_tables(connection: sqlite3.Connection, policy: SqlAccessPolicy) -> dict[str, frozenset[str]]:
    """Apply the explicit grants to ordinary tables in the primary database."""
    if sqlite3.sqlite_version_info < (3, 37, 0):
        raise RuntimeError("The SQL Agent requires SQLite 3.37 or later to identify approved tables.")
    grants = policy.as_mapping()
    return {
        row["name"].lower(): grants[row["name"].lower()]
        for row in connection.execute("PRAGMA main.table_list")
        if row["type"] == "table" and row["name"].lower() in grants
    }


def _schema_terms(text: str) -> set[str]:
    return {word.removesuffix("s") for word in re.findall(r"[^\W_]+", text.lower())}


def _relevant_tables(
    question: str, columns: dict[str, list[sqlite3.Row]], relations: dict[str, list[sqlite3.Row]],
) -> set[str]:
    terms = _schema_terms(question)
    if terms & {"staff", "headcount"}:
        terms.add("employee")
    table_terms = set().union(*(_schema_terms(name) for name in columns))
    column_terms = terms - table_terms - {"id", "name", "code"}
    selected = {
        table for table, names in columns.items()
        if terms & _schema_terms(table) or any(column_terms & _schema_terms(row["name"]) for row in names)
    }
    if not selected:
        return set(columns)

    neighbors: dict[str, set[str]] = {table: set() for table in columns}
    for table, links in relations.items():
        for link in links:
            target = link["table"].lower()
            neighbors[table].add(target)
            neighbors[target].add(table)
    # A selected association table may need its referenced tables for names and filters.
    for table in tuple(selected):
        targets = {link["table"].lower() for link in relations[table]}
        if len(targets) > 1:
            selected.update(targets)

    # Include bridge tables that make joins between selected tables possible.
    connected = set(selected)
    for start in sorted(selected):
        paths = deque([(start,)])
        visited = {start}
        while paths:
            path = paths.popleft()
            if path[-1] in selected:
                connected.update(path)
            for neighbor in sorted(neighbors[path[-1]] - visited):
                paths.append((*path, neighbor))
                visited.add(neighbor)
    return connected


def read_schema(
    path: Path, *, policy: SqlAccessPolicy = COLLEGE_SQL_POLICY, question: str = "", timeout_seconds: float = 5,
    cache_ttl_seconds: float = 300.0,
) -> SchemaSnapshot:
    resolved = path.resolve()
    cache_key: tuple | None = None
    if cache_ttl_seconds > 0:
        try:
            stat = resolved.stat()
            terms_key = tuple(sorted(_schema_terms(question)))
            cache_key = (str(resolved), policy, terms_key, stat.st_mtime_ns, stat.st_size)
            now = time.monotonic()
            with _SCHEMA_CACHE_LOCK:
                cached = _SCHEMA_CACHE.get(cache_key)
                if cached is not None and cached[0] > now:
                    _SCHEMA_CACHE.move_to_end(cache_key)
                    return cached[1]
        except OSError:
            cache_key = None
    with closing(connect_readonly(path, timeout_seconds)) as connection:
        deadline = time.monotonic() + timeout_seconds
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        grants = approved_tables(connection, policy)
        columns: dict[str, list[sqlite3.Row]] = {}
        for table, allowed in sorted(grants.items()):
            rows = [
                row for row in connection.execute("SELECT * FROM pragma_table_info(?, 'main')", (table,))
                if row["name"].lower() in allowed
            ]
            if rows:
                columns[table] = rows
        if not columns:
            raise RuntimeError("The database has no tables with approved columns.")
        identifiers = {table: {row["name"].lower() for row in rows} for table, rows in columns.items()}
        relations = {
            table: [
                row for row in connection.execute("SELECT * FROM pragma_foreign_key_list(?, 'main')", (table,))
                if row["from"].lower() in identifiers[table]
                and row["to"] and row["to"].lower() in identifiers.get(row["table"].lower(), ())
            ]
            for table in columns
        }

    def render_prompt(selected: set[str]) -> str:
        lines = ["PK = primary key, NN = not null, FK = foreign key."]
        for table, rows in columns.items():
            if table not in selected:
                continue
            name = _schema_name(table)
            compact = [
                " ".join(filter(None, (
                    _schema_name(row["name"]), row["type"] or "?",
                    "PK" if row["pk"] else "", "NN" if row["notnull"] else "",
                )))
                for row in rows
            ]
            lines.append(f"{name}({', '.join(compact)})")
            for link in relations[table]:
                if link["table"].lower() in selected:
                    target = _schema_name(link["table"])
                    lines.append(f"FK {name}.{_schema_name(link['from'])} -> {target}.{_schema_name(link['to'])}")
        return "\n".join(lines)

    descriptions = []
    for table, rows in columns.items():
        lines = [
            f"  - {row['name']} {row['type'] or 'UNDECLARED TYPE'}"
            + (" PRIMARY KEY" if row["pk"] else "")
            + (" NOT NULL" if row["notnull"] else "")
            for row in rows
        ]
        if relations[table]:
            lines += ["Relationships:", *(
                f"  - {link['from']} references {link['table']}.{link['to']}" for link in relations[table]
            )]
        descriptions.append(f"Table {table}:\n" + "\n".join(lines))
    snapshot = SchemaSnapshot(
        "\n\n".join(descriptions), render_prompt(_relevant_tables(question, columns, relations)),
        render_prompt(set(columns)),
    )
    if cache_key is not None and cache_ttl_seconds > 0:
        with _SCHEMA_CACHE_LOCK:
            _SCHEMA_CACHE[cache_key] = (time.monotonic() + cache_ttl_seconds, snapshot)
            _SCHEMA_CACHE.move_to_end(cache_key)
            while len(_SCHEMA_CACHE) > _SCHEMA_CACHE_MAX:
                _SCHEMA_CACHE.popitem(last=False)
    return snapshot


def get_schema(path: Path, *, policy: SqlAccessPolicy = COLLEGE_SQL_POLICY) -> str:
    return read_schema(path, policy=policy).full


def get_database_freshness(path: Path, timeout_seconds: float = 5.0) -> dict[str, object]:
    """Return live schema version and file modification timestamp for freshness checks."""
    resolved = path.resolve()
    stat = resolved.stat()
    with closing(connect_readonly(resolved, timeout_seconds)) as connection:
        schema_version = connection.execute("PRAGMA schema_version").fetchone()[0]
    return {
        "database": resolved.stem,
        "schema_version": int(schema_version),
        "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def json_safe(value: SqlValue | bytes) -> SqlValue:
    if isinstance(value, bytes):
        return value.hex()
    return value


@dataclass(frozen=True)
class SqlExecution:
    results: SqlResultsPayload
    source: SqlSourceMetadata


MAX_RESULT_BYTES = 1_048_576


def execute_read_only(
    database_path: Path,
    sql: str,
    query_timeout_seconds: float,
    max_result_rows: int,
    *,
    policy: SqlAccessPolicy = COLLEGE_SQL_POLICY,
) -> SqlResultsPayload:
    """Compatibility entry point for callers that only need the result rows."""
    return execute_select(database_path, sql, query_timeout_seconds, max_result_rows, policy=policy).results


def execute_select(
    database_path: Path, sql: str, query_timeout_seconds: float, max_result_rows: int,
    *, policy: SqlAccessPolicy = COLLEGE_SQL_POLICY,
) -> SqlExecution:
    """Prepare and execute the same bound query under the same SQLite authorizer."""
    from ..validation.sql_safety import validate_read_only_sql

    if query_timeout_seconds <= 0 or max_result_rows < 1:
        raise ValueError("SQL timeout and result row limits must be positive.")
    deadline = time.monotonic() + query_timeout_seconds
    with get_readonly_pool(database_path).acquire(query_timeout_seconds) as connection:
        if hasattr(connection, "setlimit"):
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_RESULT_BYTES)
        connection.set_progress_handler(
            lambda: int(time.monotonic() >= deadline),
            1000,
        )
        query = validate_read_only_sql(sql, database_path, policy=policy, connection=connection)
        cursor = connection.execute(query.statement, query.parameters)
        columns = [description[0] for description in (cursor.description or [])]
        rows: list[list[SqlValue]] = []
        truncated = False
        remaining = MAX_RESULT_BYTES
        for row in cursor:
            if time.monotonic() >= deadline:
                raise TimeoutError("SQLite query timed out.")
            values = [json_safe(value) for value in row]
            remaining -= len(json.dumps(values, ensure_ascii=False).encode("utf-8")) + 1
            if len(rows) == max_result_rows or remaining < 0:
                truncated = True
                break
            rows.append(values)
        if time.monotonic() >= deadline:
            raise TimeoutError("SQLite query timed out.")
        return SqlExecution(
            results={"columns": columns, "rows": rows, "truncated": truncated},
            source=SqlSourceMetadata(
                database=database_path.stem, dialect="sqlite", executed_at=datetime.now(timezone.utc).isoformat(),
                tables=query.tables, bound_parameter_count=len(query.parameters),
            ),
        )
