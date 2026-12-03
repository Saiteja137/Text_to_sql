from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..agents.contracts import SqlTableSource, SqlValue
from ..config.sql_policy import COLLEGE_SQL_POLICY, SqlAccessPolicy
from ..storage.database import approved_tables, connect_readonly
from ..storage.department_views import install_department_views


ValidationStage = Literal["syntax", "schema", "security"]


class SqlValidationError(ValueError):
    def __init__(self, stage: ValidationStage, detail: str) -> None:
        self.stage = stage
        super().__init__(f"{stage.capitalize()} validation failed: {detail}")


SAFE_FUNCTIONS = frozenset("""
    abs avg cast ceil ceiling char coalesce concat concat_ws count date datetime floor glob
    group_concat hex ifnull iif instr julianday length like likelihood likely lower ltrim max min
    mod nullif replace round rtrim sign strftime substr substring sum time total trim typeof
    unicode unixepoch unlikely upper
    row_number rank dense_rank percent_rank cume_dist ntile lag lead first_value last_value nth_value
""".split())


def apply_read_only_authorizer(
    connection: sqlite3.Connection, policy: SqlAccessPolicy,
) -> dict[str, set[str]]:
    grants = approved_tables(connection, policy)
    restricted = policy.department_ids is not None
    dependencies = install_department_views(connection, grants, policy.department_ids) if restricted else {}
    sources: dict[str, set[str]] = {}
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed_actions.add(sqlite3.SQLITE_RECURSIVE)
    def authorize(
        action: int, arg1: str | None, arg2: str | None, database: str | None, origin: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_READ:
            table, column = (arg1 or "").lower(), (arg2 or "").lower()
            if restricted and database == "main":
                internal = dependencies.get((origin or "").lower(), {}).get(table)
                return sqlite3.SQLITE_OK if internal is not None and (not column or column in internal) else sqlite3.SQLITE_DENY
            # SQLite reports an empty column for table reads such as COUNT(*).
            allowed = grants.get(table)
            databases = ("temp", None) if restricted else ("main", None)
            if database in databases and allowed is not None and (not column or column in allowed):
                used_columns = sources.setdefault(table, set())
                if column:
                    used_columns.add(column)
                return sqlite3.SQLITE_OK
        elif action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or arg1 or "").lower() in SAFE_FUNCTIONS:
                return sqlite3.SQLITE_OK
        elif action in allowed_actions:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    connection.set_authorizer(authorize)
    return sources


@dataclass(frozen=True)
class PreparedSelect:
    statement: str
    parameters: tuple[SqlValue | bytes, ...]
    tables: tuple[SqlTableSource, ...] = ()


def _parse_sql(sql: str) -> exp.Expression:
    if not sql.strip() or len(sql) > 10_000:
        raise SqlValidationError("syntax", "SQL is empty or exceeds the 10,000-character limit.")

    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except SqlglotError as exc:
        raise SqlValidationError("syntax", f"SQL could not be parsed: {exc}") from exc

    if len(statements) != 1 or statements[0] is None:
        raise SqlValidationError("syntax", "Provide exactly one SQL statement.")
    return statements[0]


def _is_structural_number(node: exp.Literal) -> bool:
    if node.is_string:
        return False
    if node.find_ancestor(exp.DataType, exp.WindowSpec):
        return True
    parent = node.parent
    while isinstance(parent, (exp.Paren, exp.Collate, exp.Neg)):
        parent = parent.parent
    return node.is_int and isinstance(parent, (exp.Ordered, exp.Group))


def _bind_literals(sql: str, expression: exp.Expression) -> PreparedSelect:
    """Use parser offsets to bind values without reserializing SQLite syntax."""
    values: list[tuple[int, int, SqlValue | bytes]] = []
    for node in expression.walk():
        if isinstance(node, (exp.Placeholder, exp.Parameter)):
            raise SqlValidationError("syntax", "Use SQLite literals for input values. The executor binds them automatically.")
        if isinstance(node, exp.Literal) and not _is_structural_number(node):
            if node.is_string:
                value: SqlValue | bytes = node.this
            elif node.is_int:
                integer = int(node.this)
                if integer > 2**63 - 1:
                    raise SqlValidationError("syntax", "Integer literal exceeds the supported binding range.")
                value = integer
            else:
                value = float(node.this)
                if not math.isfinite(value):
                    raise SqlValidationError("syntax", "Numeric literal exceeds the supported binding range.")
        elif isinstance(node, exp.HexString):
            start, end = node.meta["start"], node.meta["end"] + 1
            literal = sql[start:end]
            if literal.lower().startswith("x'"):
                value = bytes.fromhex(literal[2:-1])
            else:
                number = int(literal, 16)
                if number >= 2**64:
                    raise SqlValidationError("syntax", "Hexadecimal integer exceeds SQLite's 64-bit range.")
                value = number - 2**64 if number >= 2**63 else number
        else:
            continue
        values.append((node.meta["start"], node.meta["end"] + 1, value))
    fragments = []
    offset = 0
    for start, end, _ in sorted(values):
        fragments.extend((sql[offset:start], "?"))
        offset = end
    fragments.append(sql[offset:])
    return PreparedSelect("".join(fragments), tuple(value for _, _, value in sorted(values)))


def _check_schema(connection: sqlite3.Connection, query: PreparedSelect) -> None:
    try:
        # Preparing a plan resolves SQLite identifiers without running the query.
        connection.execute(f"EXPLAIN QUERY PLAN\n{query.statement}", query.parameters).fetchall()
    except sqlite3.ProgrammingError as exc:
        raise SqlValidationError("syntax", "SQLite could not prepare the bound query.") from exc
    except sqlite3.Error as exc:
        detail = str(exc)
        error_code = getattr(exc, "sqlite_errorcode", None)
        if (
            error_code == sqlite3.SQLITE_AUTH
            or detail.lower().startswith("not authorized")
            or " is prohibited" in detail.lower()
        ):
            raise SqlValidationError("security", detail) from exc
        if "syntax error" in detail.lower() or detail == "incomplete input":
            raise SqlValidationError("syntax", detail) from exc
        if error_code == sqlite3.SQLITE_ERROR or (
            error_code is None and detail.startswith(("no such ", "ambiguous column name:"))
        ):
            raise SqlValidationError("schema", detail) from exc
        raise


def validate_read_only_sql(
    sql: str,
    database_path: Path,
    timeout_seconds: float = 5.0,
    *,
    policy: SqlAccessPolicy = COLLEGE_SQL_POLICY,
    on_start: Callable[[ValidationStage], None] | None = None,
    on_pass: Callable[[ValidationStage], None] | None = None,
    connection: sqlite3.Connection | None = None,
) -> PreparedSelect:
    if on_start:
        on_start("syntax")
    statement = _parse_sql(sql)
    if on_pass:
        on_pass("syntax")

    # Only send structurally read-only candidates to SQLite for schema resolution.
    if not isinstance(statement, (exp.Select, exp.SetOperation)) or any(
        isinstance(node, (exp.DML, exp.DDL, exp.Into)) for node in statement.walk()
    ):
        if on_start:
            on_start("security")
        operation = statement.key.upper()
        raise SqlValidationError(
            "security",
            f"Rejected {operation} statement. Return one SELECT query for data retrieval only.",
        )

    if on_start:
        on_start("schema")
    if policy.department_ids is not None and any(table.args.get("db") or table.args.get("catalog") for table in statement.find_all(exp.Table)):
        raise SqlValidationError("security", "Database qualifiers are not permitted for departmental access.")
    try:
        query = _bind_literals(sql, statement)
    except (KeyError, ValueError) as exc:
        if isinstance(exc, SqlValidationError):
            raise
        raise SqlValidationError("syntax", "SQL contains a literal that could not be bound.") from exc

    def check(db: sqlite3.Connection) -> tuple[SqlTableSource, ...]:
        sources = apply_read_only_authorizer(db, policy)
        _check_schema(db, query)
        return tuple(SqlTableSource(table, tuple(sorted(columns))) for table, columns in sorted(sources.items()))

    if connection is None:
        deadline = time.monotonic() + timeout_seconds
        with closing(connect_readonly(database_path, timeout_seconds)) as db:
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            tables = check(db)
    else:
        tables = check(connection)
    if on_pass:
        on_pass("schema")
    if on_start:
        on_start("security")
    if on_pass:
        on_pass("security")
    return PreparedSelect(query.statement, query.parameters, tables)
