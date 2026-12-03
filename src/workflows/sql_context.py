"""Conversation context and cache preparation for the SQL branch."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

from ..agents.chat_context import context_counter
from ..agents.contracts import ConversationContext, SqlAgentInput
from ..config.settings import Settings
from ..observability.tracking import TrackingAgent
from ..retrieval.semantic import get_semantic_retriever
from ..storage.query_cache import get_cached_questions
from ..validation.prompt_safety import is_suspicious
from .memory_retrieval import match_cached_question, needs_conversation_context, retrieve_memory
from .question_intent import count_intent, reusable_question_intent

TIME_REFERENCE = re.compile(
    r"\b(?:today|yesterday|tomorrow|latest|current|now|last)\b"
    r"|\b(?:this|last|next)\s+(?:week|month|quarter|year)\b",
    re.IGNORECASE,
)


def prepare_sql_input(
    inputs: SqlAgentInput, *, settings: Settings, tracker: TrackingAgent, reusable: bool,
) -> SqlAgentInput:
    request = inputs.request
    question, run_id = request.question, request.request_id
    session_id, memory_scope = request.session_id, request.identity.memory_scope
    state_path = Path(settings["STATE_DB_PATH"])
    recent, examples = "", ""
    question_context = ""
    equivalent_questions: tuple[str, ...] = ()
    intent = count_intent(question)
    cache_intent = reusable_question_intent(question)
    cache_ttl = settings["QUERY_CACHE_TTL_SECONDS"]
    reusable_question = reusable and cache_ttl > 0 and not (
        needs_conversation_context(question) or TIME_REFERENCE.search(question)
    )
    cache_model = f"groq:{settings['GROQ_MODEL']}:scope:{request.identity.scope or ''}"
    if session_id and memory_scope:
        semantic = get_semantic_retriever(settings, memory_scope)
        context_limit = settings["CHAT_CONTEXT_MAX_TOKENS"]
        count_tokens, estimated = context_counter(settings["GROQ_MODEL"])
        matched_question = ""
        if reusable_question:
            tracker.record("question_cache", "running", "Matching the question against cached questions in this workspace.")
            cached_questions = get_cached_questions(state_path, memory_scope)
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
            tracker.record("question_cache", "completed", details[match], metadata={"question_match": match, **semantic_metadata})
        tracker.record("memory", "running", "Retrieving conversation history and relevant past queries.")
        retention_seconds = settings.get("MEMORY_RETENTION_DAYS", 30) * 86400
        memory = retrieve_memory(
            state_path, memory_scope, session_id, run_id, question,
            max_tokens=context_limit - count_tokens(question_context), count_tokens=count_tokens,
            cached_question=matched_question,
            semantic=semantic,
            retention_seconds=retention_seconds,
        )
        recent, examples = ("" if intent else memory.history), memory.examples
        if matched_question and any(turn["question"] == matched_question for turn in json.loads(recent or "[]")):
            question_context = ""
        context_used = count_tokens(recent) + count_tokens(examples) + count_tokens(question_context) + count_tokens(memory.summary)
        scope_context = recent if needs_conversation_context(question) else ""
        scope = hashlib.sha256(f"{memory_scope}\0{scope_context}".encode()).hexdigest()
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
    context = ConversationContext.from_memory(recent, examples, question_context, summary=memory.summary if session_id and memory_scope else "")
    return replace(
        inputs, request=replace(request, context=context),
        cache_scope=cache_model, cache_ttl_seconds=cache_ttl if reusable_question else 0,
        cache_question=cache_intent, equivalent_questions=equivalent_questions,
    )
