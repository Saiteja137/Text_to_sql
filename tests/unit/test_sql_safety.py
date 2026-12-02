from __future__ import annotations

from text_to_sql.validation.sql_safety import SqlValidationError, validate_read_only_sql

from tests.support import DatabaseTestCase


class SqlSafetyTests(DatabaseTestCase):
    def test_validator_reports_each_check(self) -> None:
        checks: list[str] = []
        validate_read_only_sql(
            "WITH staff AS (SELECT employee_id FROM employees) SELECT COUNT(*) FROM staff",
            self.database_path,
            on_pass=checks.append,
        )
        self.assertEqual(checks, ["syntax", "schema", "security"])
        for sql, stage in (
            ("SELECT * FROM", "syntax"),
            ("SELECT 1; SELECT 2", "syntax"),
            ("SELECT * FROM missing_table", "schema"),
            ("SELECT missing_column FROM employees", "schema"),
            ("INSERT INTO employees DEFAULT VALUES", "security"),
            ("DELETE FROM employees", "security"),
            ("DROP TABLE employees", "security"),
            ("TRUNCATE TABLE employees", "security"),
            ("PRAGMA table_info(employees)", "security"),
            ("SELECT load_extension('example')", "security"),
        ):
            with self.subTest(sql=sql), self.assertRaises(SqlValidationError) as error:
                validate_read_only_sql(sql, self.database_path)
            self.assertEqual(error.exception.stage, stage)
