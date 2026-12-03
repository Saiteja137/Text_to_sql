from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..storage.database import connect_readonly


ValidationStage = Literal["syntax", "schema", "security"]


class SqlValidationError(ValueError):
    def __init__(self, stage: ValidationStage, detail: str) -> None:
        self.stage = stage
        super().__init__(f"{stage.capitalize()} validation failed: {detail}")


def apply_read_only_authorizer(connection: sqlite3.Connection) -> None:
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed_actions.add(sqlite3.SQLITE_RECURSIVE)
    forbidden_functions = {"load_extension", "readfile", "writefile"}

    def authorize(action: int, arg1: str | None, arg2: str | None, *_: str) -> int:
        if action not in allowed_actions:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in forbidden_functions:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    connection.set_authorizer(authorize)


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


def _check_schema(sql: str, database_path: Path, timeout_seconds: float) -> None:
    try:
        with closing(connect_readonly(database_path, timeout_seconds)) as connection:
            apply_read_only_authorizer(connection)
            # Preparing a plan resolves SQLite identifiers without running the query.
            connection.execute(f"EXPLAIN QUERY PLAN\n{sql}").fetchall()
    except sqlite3.Error as exc:
        detail = str(exc)
        if (
            getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_AUTH
            or detail.lower().startswith("not authorized")
            or " is prohibited" in detail.lower()
        ):
            raise SqlValidationError("security", detail) from exc
        if "syntax error" in detail.lower() or detail == "incomplete input":
            raise SqlValidationError("syntax", detail) from exc
        raise SqlValidationError("schema", detail) from exc


def validate_read_only_sql(
    sql: str,
    database_path: Path,
    timeout_seconds: float = 5.0,
    *,
    on_start: Callable[[ValidationStage], None] | None = None,
    on_pass: Callable[[ValidationStage], None] | None = None,
) -> None:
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
    _check_schema(sql, database_path, timeout_seconds)
    if on_pass:
        on_pass("schema")
    if on_start:
        on_start("security")
    if on_pass:
        on_pass("security")
