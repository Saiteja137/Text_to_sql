from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.config.sql_policy import COLLEGE_SQL_POLICY, SqlAccessPolicy
from src.storage.database import SCHEMA_SQL, execute_read_only, initialize_database
from src.storage.pool import close_all_pools


class CollegeDatabaseTests(unittest.TestCase):
    def test_seed_upgrades_existing_college_database_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            try:
                path = Path(directory) / "college.db"
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.executescript(SCHEMA_SQL)
                    connection.execute(
                        "INSERT INTO students VALUES (101, ?, ?, ?, ?)",
                        ("Amira K.", "amira.khan@example.edu", "Artificial Intelligence", 2023),
                    )

                initialize_database(path)
                initialize_database(path)

                with closing(sqlite3.connect(path)) as connection:
                    self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                    self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
                    self.assertEqual(connection.execute("SELECT COUNT(*) FROM enrollments").fetchone(), (592,))
                    self.assertEqual(
                        connection.execute("SELECT student_name FROM students WHERE student_id = 101").fetchone(),
                        ("Amira K.",),
                    )
                    self.assertEqual(
                        connection.execute(
                            """SELECT COUNT(*) FROM students WHERE department_id IS NULL OR home_city IS NULL
                               OR gpa IS NULL OR academic_status IS NULL OR scholarship_percent IS NULL"""
                        ).fetchone(), (0,),
                    )

                sample_columns = sorted(COLLEGE_SQL_POLICY.as_mapping()["students"] | {"email"})
                results = execute_read_only(
                    path, "SELECT * FROM students ORDER BY student_id", 5, 300,
                    policy=SqlAccessPolicy.from_columns({"students": sample_columns}),
                )
                self.assertEqual(len(results["rows"]), 300)
                self.assertEqual(len(results["columns"]), 10)
                self.assertFalse(results["truncated"])
            finally:
                close_all_pools()
