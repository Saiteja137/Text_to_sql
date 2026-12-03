"""Install server-defined row filters on a fresh read-only college connection."""

from __future__ import annotations

import sqlite3


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def install_department_views(
    connection: sqlite3.Connection, grants: dict[str, frozenset[str]], departments: tuple[int, ...],
) -> dict[str, dict[str, frozenset[str]]]:
    """Return the base-table reads that SQLite may perform inside these trusted views."""
    # SQLite does not allow bound parameters in view DDL. These integers are resolved by backend policy.
    allowed = ", ".join(str(department) for department in departments) or "NULL"
    dependencies = {}
    connection.execute("PRAGMA query_only = OFF")
    try:
        for table, columns in grants.items():
            name = _identifier(table)
            selected = ", ".join(f"r.{_identifier(column)}" for column in sorted(columns))
            if table == "enrollments":
                predicate = f"""
                    EXISTS (SELECT 1 FROM main.students s
                            WHERE s.student_id = r.student_id AND s.department_id IN ({allowed}))
                    AND EXISTS (SELECT 1 FROM main.courses c
                                WHERE c.course_id = r.course_id AND c.department_id IN ({allowed}))
                """
                dependencies[table] = {
                    table: columns | {"student_id", "course_id"},
                    "students": frozenset({"student_id", "department_id"}),
                    "courses": frozenset({"course_id", "department_id"}),
                }
            else:
                predicate = f"r.department_id IN ({allowed})"
                dependencies[table] = {table: columns | {"department_id"}}
            connection.execute(f"CREATE TEMP VIEW {name} AS SELECT {selected} FROM main.{name} r WHERE {predicate}")
    finally:
        connection.execute("PRAGMA query_only = ON")
    return dependencies
