from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from unittest.mock import patch

from src.agents.contracts import AgentRequest, AgentStatus, Intent, MultiAgentState, SqlAgentInput, UserIdentity
from src.agents.sql_agent import run_sql_agent
from src.config.sql_policy import SqlAccessPolicy
from src.validation.sql_safety import validate_read_only_sql
from tests.support import DatabaseTestCase, FakeGroq


class StandaloneSqlAgentTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_TIMEOUT_SECONDS": 2,
            "MAX_GENERATION_ATTEMPTS": 2,
            "MAX_RESULT_ROWS": 5,
        }
        self.request = AgentRequest("sql-run", UserIdentity(None), None, "List employees by name", Intent.SQL)

    def test_binds_values_and_returns_evidence_without_chat_or_tracking(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as db, db:
            db.execute("UPDATE employees SET employee_name = ? WHERE employee_id = 1", ("Léa O'Brien",))
        sql = """SELECT employee_name, employee_id FROM employees
                 WHERE employee_name = 'Léa O''Brien' AND employee_id > 0 ORDER BY 2 LIMIT 3"""
        prepared = validate_read_only_sql(sql, self.database_path)
        self.assertIn("WHERE employee_name = ? AND employee_id > ? ORDER BY 2 LIMIT ?", prepared.statement)
        self.assertEqual(prepared.parameters, ("Léa O'Brien", 0, 3))
        client = FakeGroq([sql])
        output = run_sql_agent(SqlAgentInput(self.request), settings=self.settings, client=client)
        self.assertEqual(output.status, AgentStatus.SUCCEEDED)
        evidence = output.evidence
        assert evidence is not None and evidence.source is not None
        self.assertEqual(evidence.query, sql)
        self.assertEqual(evidence.results.rows, (("Léa O'Brien", 1),))
        self.assertEqual(evidence.source.tables[0].table, "employees")
        self.assertEqual(evidence.source.tables[0].columns, ("employee_id", "employee_name"))
        self.assertEqual(evidence.source.bound_parameter_count, 3)
        self.assertEqual(evidence.source.dialect, "sqlite")
        self.assertIsNotNone(datetime.fromisoformat(evidence.source.executed_at).tzinfo)
        self.assertIn("employees(", client.requests[0][1])
        self.assertNotIn("students(", client.requests[0][1])
        self.assertNotIn("email", client.requests[0][1])
        state = MultiAgentState(self.request).merge(output)
        self.assertEqual(state.agent_statuses["sql"], AgentStatus.SUCCEEDED)
        self.assertIsNone(state.final_response)
        self.assertEqual(client.call_count, 1)

    def test_invalid_sql_is_corrected_within_budget_and_empty_results_succeed(self) -> None:
        client = FakeGroq(["SELECT employee_name FROM", "SELECT employee_name FROM employees WHERE employee_id = -1"])
        output = run_sql_agent(SqlAgentInput(self.request), settings=self.settings, client=client)
        self.assertEqual((output.status, output.attempts), (AgentStatus.SUCCEEDED, 2))
        self.assertIn("Syntax validation failed", client.requests[1][3])
        assert output.evidence is not None
        self.assertEqual(output.evidence.results.rows, ())
        self.assertFalse(output.evidence.results.truncated)

    def test_unauthorized_sql_never_reaches_execution(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as db, db:
            db.execute("CREATE TABLE internal_notes (note TEXT)")
        for sql in (
            "DELETE FROM employees",
            "SELECT employee_name FROM employees ORDER BY salary",
            "WITH staff AS (SELECT email FROM employees) SELECT email FROM staff",
            "SELECT note FROM internal_notes",
            "SELECT randomblob(10)",
        ):
            with self.subTest(sql=sql), patch("src.agents.sql_agent.execute_select") as execute:
                client = FakeGroq([sql] * 2)
                output = run_sql_agent(SqlAgentInput(self.request), settings=self.settings, client=client)
                self.assertEqual((output.status, output.attempts), (AgentStatus.FAILED, 2))
                self.assertIsNone(output.evidence)
                self.assertIn("Security validation failed", output.errors[0].message)
                execute.assert_not_called()
        with closing(sqlite3.connect(self.database_path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM employees").fetchone(), (10,))

    def test_policy_changes_cannot_reuse_previous_sql(self) -> None:
        inputs = SqlAgentInput(self.request, cache_scope="test", cache_ttl_seconds=60)
        client = FakeGroq(["SELECT salary FROM employees", "SELECT employee_name FROM employees ORDER BY employee_id"])
        first = run_sql_agent(inputs, client=client, settings={
            **self.settings, "SQL_ACCESS_POLICY": SqlAccessPolicy.from_columns({"employees": ["salary"]}),
        })
        second = run_sql_agent(inputs, settings=self.settings, client=client)
        self.assertEqual(client.call_count, 2)
        self.assertEqual((first.status, second.status), (AgentStatus.SUCCEEDED, AgentStatus.SUCCEEDED))
        assert second.evidence is not None
        self.assertEqual(second.evidence.results.columns, ("employee_name",))
        self.assertEqual(len(second.evidence.results.rows), 5)
        self.assertTrue(second.evidence.results.truncated)

    def test_missing_database_returns_failure_before_sql_generation(self) -> None:
        client = FakeGroq([])
        output = run_sql_agent(SqlAgentInput(self.request), client=client, settings={
            **self.settings, "DATABASE_PATH": self.root / "missing.db",
        })
        self.assertEqual(output.status, AgentStatus.FAILED)
        self.assertEqual(output.errors[0].code, "database_unavailable")
        self.assertIsNone(output.evidence)
        self.assertEqual(client.call_count, 0)

    def test_execution_timeout_does_not_trigger_model_correction(self) -> None:
        sql = """WITH RECURSIVE numbers(n) AS (
                   SELECT 1 UNION ALL SELECT n + 1 FROM numbers WHERE n < 10000000
                 ) SELECT SUM(n) AS total FROM numbers"""
        client = FakeGroq([sql])
        output = run_sql_agent(SqlAgentInput(self.request), client=client, settings={
            **self.settings, "QUERY_TIMEOUT_SECONDS": 0.1,
        })
        self.assertEqual(output.status, AgentStatus.FAILED)
        self.assertEqual((output.errors[0].code, output.errors[0].stage), ("database_timeout", "execution"))
        self.assertEqual(client.call_count, 1)
