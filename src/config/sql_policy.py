"""Server-owned table and column grants for the SQLite agent."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SqlAccessPolicy:
    tables: tuple[tuple[str, tuple[str, ...]], ...]
    department_ids: tuple[int, ...] | None = None

    @classmethod
    def from_columns(cls, columns: Mapping[str, Sequence[str]]) -> SqlAccessPolicy:
        if not columns or any(
            not isinstance(table, str) or not table.strip() or table.lower().startswith("sqlite_")
            or type(names) not in (list, tuple) or not names
            or any(not isinstance(name, str) or not name.strip() or name == "*" for name in names)
            for table, names in columns.items()
        ):
            raise ValueError("SQL_APPROVED_COLUMNS must map table names to nonempty lists of explicit column names.")
        return cls(tuple(sorted(
            (table.lower(), tuple(sorted({name.lower() for name in names}))) for table, names in columns.items()
        )))

    def as_mapping(self) -> dict[str, frozenset[str]]:
        return {table: frozenset(columns) for table, columns in self.tables}

    def for_departments(self, ids: tuple[int, ...]) -> SqlAccessPolicy:
        if any(type(value) is not int or not 0 < value < 2**63 for value in ids):
            raise ValueError("Invalid department grant.")
        allowed = {"departments", "employees", "students", "courses", "enrollments"}
        return SqlAccessPolicy(tuple(entry for entry in self.tables if entry[0] in allowed), ids)


COLLEGE_SQL_POLICY = SqlAccessPolicy.from_columns({
    "departments": ("department_id", "department_name", "office_location"),
    "employees": ("employee_id", "employee_name", "department_id", "hire_date"),
    "students": (
        "student_id", "student_name", "program", "enrollment_year", "department_id",
        "home_city", "gpa", "academic_status", "scholarship_percent",
    ),
    "courses": ("course_id", "course_name", "department_id", "credits"),
    "enrollments": ("enrollment_id", "student_id", "course_id", "semester", "grade"),
})


def configured_sql_policy(value: str | None) -> SqlAccessPolicy:
    if value is None:
        return COLLEGE_SQL_POLICY
    try:
        columns = json.loads(value)
    except ValueError as exc:
        raise ValueError("SQL_APPROVED_COLUMNS must be a JSON object.") from exc
    if not isinstance(columns, dict):
        raise ValueError("SQL_APPROVED_COLUMNS must be a JSON object.")
    return SqlAccessPolicy.from_columns(columns)
