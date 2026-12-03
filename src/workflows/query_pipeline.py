"""Run one accepted query from memory retrieval to its final response."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from pathlib import Path

from ..agents.answer_agent import ANSWER_CACHE_VERSION, generate_answer, grouped_count_answer
from ..agents.chat_context import context_counter
from ..agents.groq_client import GroqClient, GroqClientError
from ..config.settings import Settings
from ..prompts import ANSWER_PROMPT_REVISION, SQL_PROMPT_REVISION
from ..storage.database import execute_read_only
from ..storage.query_cache import (
    answer_evidence_hash, cache_answer, cache_question_context, get_cached_answer, get_cached_questions, question_cache_key,
)
from ..observability.tracking import TrackingAgent
from ..validation.prompt_safety import is_safe_answer, is_suspicious
from ..retrieval.semantic import get_semantic_retriever
from .langgraph_workflow import GenerationError, UnsupportedQuestion, run_sql_workflow
from .memory_retrieval import match_cached_question, needs_conversation_context, retrieve_memory
from .question_intent import (
    COLLEGE_ASSISTANT_SCOPE, EMPLOYEES_BY_DEPARTMENT, conversational_reply, count_intent, reusable_question_intent,
)

logger = logging.getLogger(__name__)
TIME_REFERENCE = re.compile(r"\b(?:today|yesterday|tomorrow|latest|current|now|last)\b", re.IGNORECASE)


def run_pipeline(
    settings: Settings, run_id: str, question: str,
    session_id: str | None, workspace_id: str | None,
) -> None:
    state_path = Path(settings["STATE_DB_PATH"])
    tracker = TrackingAgent(state_path, run_id)
    stage = "workflow"
    try:
        reply = conversational_reply(question) if session_id else None
        if reply is not None:
            tracker.record("response", "completed", "Replied to a conversational message.", metadata={"answer": reply})
            return
        recent, examples = "", ""
        question_context = ""
        equivalent_questions: tuple[str, ...] = ()
        intent = count_intent(question)
        cache_intent = reusable_question_intent(question)
        cache_ttl = settings["QUERY_CACHE_TTL_SECONDS"]
        reusable_question = cache_ttl > 0 and not (
            needs_conversation_context(question) or TIME_REFERENCE.search(question)
        )
        cache_model = f"groq:{settings['GROQ_MODEL']}"
        if session_id and workspace_id:
            semantic = get_semantic_retriever(settings, workspace_id)
            context_limit = settings["CHAT_CONTEXT_MAX_TOKENS"]
            count_tokens, estimated = context_counter(settings["GROQ_MODEL"])
            matched_question = ""
            if reusable_question:
                stage = "question_cache"
                tracker.record(stage, "running", "Matching the question against cached questions in this workspace.")
                cached_questions = get_cached_questions(state_path, workspace_id)
                matched, shared, exact = match_cached_question(question, cached_questions)
                semantic_metadata = {"retrieval_method": "semantic_hybrid" if semantic else "lexical"}
                semantic_equivalent = False
                if semantic and not exact:
                    ranked = semantic.rank(question, [q for q in cached_questions if not is_suspicious(q)])
                    decisions = []
                    for candidate in ranked[:3]:
                        accepted, confidence, reason = semantic.equivalent(question, candidate.question)
                        decisions.append({
                            "question": candidate.question,
                            "semantic_score": round(candidate.semantic_score, 4),
                            "keyword_score": round(candidate.keyword_score, 4),
                            "equivalence_score": round(confidence, 4),
                            "accepted": accepted, "reason": reason,
                        })
                        if accepted:
                            matched, exact, semantic_equivalent = candidate.question, True, True
                            break
                    if not exact and ranked:
                        matched, shared = ranked[0].question, []
                    semantic_metadata["candidates"] = decisions
                if cache_intent is not None:
                    equivalent_questions = tuple(sorted({
                        question, *(saved for saved in cached_questions if reusable_question_intent(saved) == cache_intent),
                    }))
                if semantic_equivalent:
                    equivalent_questions = tuple(dict.fromkeys((
                        *equivalent_questions, matched, reusable_question_intent(matched) or matched,
                    )))
                if matched and not exact:
                    hint = json.dumps({"question": matched[:350], "shared_terms": shared}, ensure_ascii=False)
                    if count_tokens(hint) <= min(256, context_limit // 4):
                        question_context = hint
                        matched_question = matched
                match = "semantic" if semantic_equivalent else "partial" if question_context else "exact" if exact else "miss"
                details = {
                    "exact": "Found an equivalent question in the context cache. SQL reuse is checked separately.",
                    "semantic": "The local model verified equivalent meaning. Checking scoped SQL and fresh answer evidence.",
                    "partial": "Found related question context; equivalence was not established, so fresh SQL is required.",
                    "miss": "No usable cached question context was found.",
                }
                tracker.record(stage, "completed", details[match], metadata={"question_match": match, **semantic_metadata})
            stage = "memory"
            tracker.record("memory", "running", "Retrieving conversation history and relevant past queries.")
            memory = retrieve_memory(
                state_path, workspace_id, session_id, run_id, question,
                max_tokens=context_limit - count_tokens(question_context), count_tokens=count_tokens,
                cached_question=matched_question,
                semantic=semantic,
            )
            recent, examples = ("" if intent else memory.history), memory.examples
            if matched_question and any(turn["question"] == matched_question for turn in json.loads(recent or "[]")):
                question_context = ""
            context_used = count_tokens(recent) + count_tokens(examples) + count_tokens(question_context)
            scope_context = recent if needs_conversation_context(question) else ""
            scope = hashlib.sha256(f"{workspace_id}\0{scope_context}".encode()).hexdigest()
            cache_model = f"{cache_model}:chat:{scope}"
            if memory.repeated_question:
                memory_detail = "Found an equivalent question in conversation memory."
            elif recent or examples:
                memory_detail = f"Loaded conversation memory ({memory.mode})."
            else:
                memory_detail = "No relevant memory found."
            tracker.record(
                "memory", "completed",
                memory_detail,
                metadata={
                    "memory_mode": memory.mode,
                    "retrieval_method": "semantic_hybrid" if semantic else "lexical",
                    "repeated_question": memory.repeated_question,
                    "recent_history_seconds": round(memory.recent_seconds, 4),
                    "long_term_retrieval_seconds": round(memory.retrieval_seconds, 4),
                    "context": {
                        "used_tokens": context_used,
                        "max_tokens": context_limit,
                        "estimated": estimated,
                    },
                },
            )
            stage = "workflow"
        client = GroqClient(
            settings["GROQ_API_KEY"], settings["GROQ_MODEL"], settings["GROQ_TIMEOUT_SECONDS"],
            on_usage=tracker.record_model_call,
        )
        sql, attempts, schema_identity = run_sql_workflow(
            question=question,
            database_path=str(settings["DATABASE_PATH"]),
            max_attempts=settings["MAX_GENERATION_ATTEMPTS"],
            query_timeout_seconds=settings["QUERY_TIMEOUT_SECONDS"],
            client=client,
            tracker=tracker,
            cache_store_path=state_path,
            cache_model=f"{cache_model}:{SQL_PROMPT_REVISION}",
            cache_ttl_seconds=cache_ttl if reusable_question else 0,
            cache_question=cache_intent,
            equivalent_questions=equivalent_questions,
            conversation_history=recent,
            memory_examples=examples,
            question_cache_context=question_context,
        )
        stage = "execution"
        tracker.record(
            "execution",
            "running",
            "Executing the validated query through a read-only connection.",
            attempt=attempts,
            metadata={"sql": sql},
        )
        results = execute_read_only(
            Path(settings["DATABASE_PATH"]),
            sql,
            settings["QUERY_TIMEOUT_SECONDS"],
            settings["MAX_RESULT_ROWS"],
        )
        tracker.record(
            "execution",
            "completed",
            "Query executed successfully through a read-only connection.",
            attempt=attempts,
            metadata={"results": results},
        )
        answer = None
        if session_id:
            stage = "answer"
            grounded_count = grouped_count_answer(results, employee_department_report=intent == EMPLOYEES_BY_DEPARTMENT)
            answer_version = "grounded-count-v1" if grounded_count else f"{ANSWER_CACHE_VERSION}:{ANSWER_PROMPT_REVISION}"
            answer_model = f"{cache_model}:{answer_version}"
            answer_cache_entry = None
            if workspace_id and reusable_question and not results["truncated"]:
                answer_cache_entry = (
                    question_cache_key(cache_intent or question, schema_identity, answer_model),
                    answer_evidence_hash(sql, results),
                )
                answer = get_cached_answer(state_path, *answer_cache_entry)
                if answer is None:
                    # Equivalent phrasing may have used the local count renderer.
                    # Check both current renderer versions against identical fresh evidence.
                    answer_models = dict.fromkeys((
                        answer_model, f"{cache_model}:grounded-count-v1",
                        f"{cache_model}:{ANSWER_CACHE_VERSION}:{ANSWER_PROMPT_REVISION}",
                    ))
                    for alias in dict.fromkeys((cache_intent or question, *equivalent_questions)):
                        for alias_model in answer_models:
                            alias_key = question_cache_key(alias, schema_identity, alias_model)
                            if alias_key == answer_cache_entry[0]:
                                continue
                            answer = get_cached_answer(state_path, alias_key, answer_cache_entry[1])
                            if answer is not None:
                                break
                        if answer is not None:
                            break
                if answer is not None and not is_safe_answer(answer):
                    answer = None
            question_cache_hit = answer is not None
            if question_cache_hit:
                tracker.record(
                    "answer", "completed", "Reused an answer from the question cache after verifying the fresh SQL results.",
                    metadata={"answer_cache_hit": True, "question_cache_hit": question_cache_hit},
                )
            else:
                if grounded_count is not None:
                    answer = grounded_count
                    tracker.record("answer", "completed", "Formatted grouped counts directly from the fresh query rows.")
                else:
                    answer = generate_answer(
                        client, tracker, question, sql, results, settings["MAX_GENERATION_ATTEMPTS"],
                        conversation_history=recent, memory_examples=examples,
                    )
            if answer_cache_entry is not None and answer is not None:
                cache_answer(state_path, *answer_cache_entry, answer, cache_ttl)
            if workspace_id and reusable_question and answer is not None:
                cache_question_context(state_path, workspace_id, question, cache_ttl)
        stage = "response"
        tracker.record("response", "running", "Publishing the completed response.")
        tracker.record(
            "response",
            "completed",
            "The chat answer is ready." if answer else "Query results are ready.",
            metadata={"answer": answer},
        )
    except UnsupportedQuestion as exc:
        if session_id:
            tracker.record(
                "response", "completed", "Replied with the kinds of questions the college database can answer.",
                metadata={"answer": COLLEGE_ASSISTANT_SCOPE},
            )
        else:
            tracker.record("evaluation", "failed", str(exc))
    except GenerationError:
        # The workflow already recorded the final error and attempt count.
        return
    except (GroqClientError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.error("Query workflow failed run_id=%s error=%s", run_id, exc)
        tracker.record(stage, "failed", f"Workflow stopped: {exc}")
