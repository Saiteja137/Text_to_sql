import json
import unittest
from unittest.mock import patch

import httpx
from groq import APIStatusError, Groq

from text_to_sql.agents.groq_client import GroqClient, RetryableGroqError


class GroqClientTests(unittest.TestCase):
    def test_streams_answer_text_and_reads_groq_usage(self) -> None:
        model = "openai/gpt-oss-120b"
        chunks = [
            {"choices": [{"index": 0, "delta": {"reasoning": "Private reasoning", "content": "There are "}}]},
            {"choices": [{"index": 0, "delta": {"content": "300 students."}}]},
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "x_groq": {"id": "req_test", "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}},
            },
        ]

        def reply(request: httpx.Request) -> httpx.Response:
            self.assertTrue(json.loads(request.content)["stream"])
            common = {"id": "completion", "object": "chat.completion.chunk", "created": 0, "model": model}
            body = "".join(f"data: {json.dumps(common | chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

        drafts, usage = [], []
        with httpx.Client(transport=httpx.MockTransport(reply)) as http_client:
            with Groq(api_key="test", http_client=http_client, max_retries=0) as sdk:
                with patch("text_to_sql.agents.groq_client.Groq", return_value=sdk):
                    client = GroqClient("test", model, on_usage=usage.append)
                    answer = client.answer_question('{"question":"Count students"}', on_text=drafts.append)
        self.assertEqual(answer, "There are 300 students.")
        self.assertEqual(drafts, ["There are ", answer])
        self.assertEqual(usage[0].total_tokens, 28)

    def test_rate_limited_call_records_time_without_a_token_estimate(self) -> None:
        response = httpx.Response(
            429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        )
        observations = []
        with patch("text_to_sql.agents.groq_client.Groq") as sdk:
            sdk.return_value.chat.completions.create.side_effect = APIStatusError(
                "Rate limited", response=response, body={"code": "rate_limit_exceeded"},
            )
            client = GroqClient("test-groq-key", "openai/gpt-oss-120b", on_usage=observations.append)
            with self.assertRaises(RetryableGroqError):
                client.generate_and_evaluate("Count students", "Table students: student_id INTEGER")
        self.assertEqual(len(observations), 1)
        call = observations[0]
        self.assertGreaterEqual(call.elapsed_seconds, 0)
        self.assertEqual((call.prompt_tokens, call.completion_tokens, call.total_tokens), (None, None, None))

    def test_serializes_structured_chat_request_with_native_sdk(self) -> None:
        model = "openai/gpt-oss-120b"

        def reply(request: httpx.Request) -> httpx.Response:
            self.assertEqual(str(request.url), "https://api.groq.com/openai/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer test-groq-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], model)
            self.assertEqual(body["messages"][0]["role"], "system")
            self.assertIn("Count students", body["messages"][1]["content"])
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            self.assertFalse(body["stream"])
            return httpx.Response(200, json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "usage": {"prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36},
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"sql":"SELECT COUNT(*) FROM students","relevant":true,"reason":"Counts students."}',
                    },
                }],
            })

        usage = []
        with httpx.Client(transport=httpx.MockTransport(reply)) as http_client:
            with Groq(api_key="test-groq-key", http_client=http_client, max_retries=0) as sdk:
                with patch("text_to_sql.agents.groq_client.Groq", return_value=sdk) as constructor:
                    result = GroqClient("test-groq-key", model, on_usage=usage.append).generate_and_evaluate(
                        "Count students", "Table students: student_id INTEGER",
                    )
                self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
        self.assertEqual(result.sql, "SELECT COUNT(*) FROM students")
        self.assertTrue(result.relevant)
        self.assertEqual(len(usage), 1)
        call = usage[0]
        self.assertEqual((call.operation, call.prompt_tokens, call.completion_tokens, call.total_tokens),
                         ("generate_and_evaluate", 24, 12, 36))
        self.assertGreaterEqual(call.elapsed_seconds, 0)
