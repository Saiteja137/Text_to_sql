"""Recognize equivalent wording for self-contained college count questions."""

import re

EMPLOYEES_BY_DEPARTMENT = "count employees by department"
_EMPLOYEES = r"(?:employees?|employtees?|staff(?: members?)?)"
_DEPARTMENTS = r"(?:(?:in|for) (?:each|every) department|(?:by|per) department)"
_COUNT = r"(?:(?:show|give|tell) me )?(?:the )?(?:count(?: of)?|number of|total number of)"
_DEPARTMENT_COUNT = re.compile(
    rf"(?:how many {_EMPLOYEES}(?: (?:are|work|are there))? {_DEPARTMENTS}"
    rf"|how many {_EMPLOYEES} does (?:each|every) department have"
    rf"|{_COUNT} {_EMPLOYEES} {_DEPARTMENTS}"
    rf"|(?:employee count|staff count|headcount) {_DEPARTMENTS})"
)
_TOTAL_COUNT = re.compile(
    rf"(?:how many (?P<asked>{_EMPLOYEES}|students|courses|enrollments)(?: are there)?"
    rf"|{_COUNT} (?P<counted>{_EMPLOYEES}|students|courses|enrollments))"
)


def count_intent(question: str) -> str | None:
    """Require an entire match so filters, comparisons, and follow-ups keep their own meaning."""
    text = " ".join(question.casefold().split()).rstrip("?.!").rstrip()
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
