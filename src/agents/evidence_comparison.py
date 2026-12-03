"""Conservative comparisons of statements with matching wording and scope."""

import re
from collections import defaultdict
from decimal import Decimal

_NUMBER = re.compile(r"(?<![\w-])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_STANCE = re.compile(r"\b(not allowed|not required|permitted|allowed|prohibited|required|optional)\b")
_STANCE_VALUES = {
    "not allowed": ("permission", "no"), "prohibited": ("permission", "no"),
    "permitted": ("permission", "yes"), "allowed": ("permission", "yes"),
    "not required": ("requirement", "no"), "optional": ("requirement", "no"),
    "required": ("requirement", "yes"),
}
_JOINING_WORDS = {"are", "is", "the", "a", "an"}


def _statements(text: str):
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.casefold()):
        if re.search(r"\b(at least|at most|up to|no more|no less|between|around|about|or)\b|[<>≤≥]|\d[-–/]\d", sentence):
            continue
        numbers, stances = list(_NUMBER.finditer(sentence)), list(_STANCE.finditer(sentence))
        if len(numbers) == 1 and not stances:
            match = numbers[0]
            kind, value = "number", Decimal(match[0].replace(",", ""))
        elif len(stances) == 1 and not numbers:
            match = stances[0]
            kind, value = _STANCE_VALUES[match[0]]
        else:
            continue
        wording = sentence[:match.start()] + " " + sentence[match.end():]
        tokens = tuple(word for word in re.findall(r"\w+|[%$€£]", wording) if word not in _JOINING_WORDS)
        if len(tokens) >= 2:
            yield (kind, tokens), value


def has_matching_disagreement(first: str, second: str) -> bool:
    """Compare exact statement frames after removing a single value or stance."""
    def readings(text):
        values = defaultdict(set)
        for key, value in _statements(text):
            values[key].add(value)
        return values

    earlier, later = readings(first), readings(second)
    return any(len(earlier[key]) == len(later[key]) == 1 and earlier[key] != later[key] for key in earlier.keys() & later.keys())
