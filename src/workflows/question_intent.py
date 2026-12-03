"""Recognize conversational messages and equivalent college count questions."""

import re

EMPLOYEES_BY_DEPARTMENT = "count employees by department"
COLLEGE_ASSISTANT_SCOPE = (
    "I can help with questions about the college database, including students, courses, enrollments, and departments. "
    "For example, you can ask how many students enrolled each year."
)
_GREETINGS = {"hi", "hi there", "hello", "hello there", "hey", "hey there", "good morning", "good afternoon", "good evening"}
_THANKS = {"thank you", "thanks", "thanks a lot", "thank you so much"}
_HELP = {"help", "can you help me", "what can you do", "how can you help", "what can i ask", "who are you"}
_EMPLOYEES = r"(?:employees?|employtees?|employess|staff(?: members?)?)"
_DEPARTMENT = r"(?:department|departrment)"
_DEPARTMENTS = rf"(?:(?:in|for) (?:each|eacj|every) {_DEPARTMENT}|(?:by|per) {_DEPARTMENT})"
_COUNT = r"(?:(?:show|give|tell) me )?(?:the )?(?:count(?: of)?|number of|total number of)"
_DEPARTMENT_COUNT = re.compile(
    rf"(?:how many {_EMPLOYEES}(?: (?:are|work|are there))? {_DEPARTMENTS}"
    rf"|how many {_EMPLOYEES} does (?:each|every) department have"
    rf"|{_COUNT} {_EMPLOYEES} {_DEPARTMENTS}"
    rf"|{_COUNT} {_EMPLOYEES} from {_DEPARTMENT}s"
    rf"|(?:employee count|staff count|headcount) {_DEPARTMENTS})"
)
_TOTAL_COUNT = re.compile(
    rf"(?:how many (?P<asked>{_EMPLOYEES}|students|courses|enrollments)(?: are there)?"
    rf"|{_COUNT} (?P<counted>{_EMPLOYEES}|students|courses|enrollments))"
)
_LIST_REQUEST = re.compile(
    r"(?:(?:can|could|would) you )?(?:list|show(?: me)?|give me) (?:the )?"
)


def count_intent(question: str) -> str | None:
    """Require an entire match so filters, comparisons, and follow-ups keep their own meaning."""
    text = " ".join(question.casefold().split()).rstrip("?.!]").rstrip()
    text = text.removeprefix("please ").removesuffix(" please")
    if _DEPARTMENT_COUNT.fullmatch(text):
        return EMPLOYEES_BY_DEPARTMENT
    match = _TOTAL_COUNT.fullmatch(text)
    if match is None:
        return None
    entity = match["asked"] or match["counted"]
    if re.fullmatch(_EMPLOYEES, entity):
        entity = "employees"
    return f"count {entity}"


def explicit_list_intent(question: str) -> str | None:
    """Normalize interchangeable request wording while retaining the complete subject and filters."""
    if any(char in question for char in "\"'`\\"):
        return None
    text = " ".join(question.casefold().split()).removeprefix("please ").rstrip("?!").rstrip()
    match = _LIST_REQUEST.match(text)
    if not match:
        return None
    subject = text[match.end():].removesuffix(" please")
    if not subject:
        return None
    return f"list {subject}"


def reusable_question_intent(question: str) -> str | None:
    return count_intent(question) or explicit_list_intent(question)


def conversational_reply(message: str) -> str | None:
    text = " ".join(message.casefold().split()).strip(" .!?")
    if text in _GREETINGS:
        return "Hi! I'm the Student Assistant. Ask me about students, courses, enrollments, or departments."
    if text in _THANKS:
        return "You're welcome! Feel free to ask another question about the college."
    if text in _HELP:
        return COLLEGE_ASSISTANT_SCOPE
    if text in {"how are you", "how are you doing"}:
        return "I'm ready to help. What would you like to know about the college?"
    return None
