"""Rule-based operator of a hardware request: the Intent_Match predicate.

Semantic similarity finds requests about the same objects; the operator states
what must be done with them (cheapest offer, fastest delivery, maximum quantity,
comparison, ...). A stored plan is applicable only when both operators agree.
The rules are deliberately small and domain-specific; ``other`` disables the
filter so that unknown wording falls back to similarity alone.
"""
import re

INTENT_VERSION = "operator_rules_v1"
UNKNOWN = "other"
OPERATORS = (
    "clarify", "currency_compare", "order_total", "max_quantity", "purchase_kit",
    "compatibility", "list_all", "fastest", "cheapest", "compare", "documentation",
)

_CATEGORIES = {
    "laptop": r"ноут",
    "monitor": r"монітор",
    "dock": r"док-станц|\bдок(?:и|ів|ом|у)?\b|\bdock\b",
    "cable": r"кабел",
}
_NEGATED = re.compile(r"(?:а\s+)?не\s+(?:максимальн\w*\s+кількість|повний\s+перелік)")
_RULES = (
    ("clarify", r"не визначив|що ти запитаєш|які (?:саме )?(?:дані|потреби|питання)"),
    ("currency_compare", r"\d[\d\s]*\s*(?:usd|доларів|долари)\b"),
    ("order_total", r"offer_id|\boffers?\s+\d|пропозиці\w*\s+\d{4}"),
    ("max_quantity", r"найбільш\w* кількість|максимум|максимальн\w* кількість|сумарно|"
                     r"скільки\s+\S+(?:\s+\S+){0,4}\s+можна|набрати потрібну кількість"),
)
_PURCHASE = r"\bкупи\b|купуємо|купити|докупи|облаштуй|придба|найдешевш"
_CHECK = r"\bчи\b|перевір|сумісн|підключ|вивести"
_LIST_ALL = r"(?:всіх|усіх)\s+постачальник|переліч|хто продає|назви всіх"
_FASTEST = r"найшвидш|якнайшвидш|найкоротш|найраніше|терміново"
_CHEAPEST = r"дешевш|мінімальн\w* ціну|найменш\w*(?:\s+\w+)?\s+цін"
_COMPARE = r"порівня|чим відрізняються"
_DOCUMENTATION = r"документ|джерел|підтвердж|доказ"


def categories(text: str) -> set[str]:
    return {name for name, pattern in _CATEGORIES.items() if re.search(pattern, text)}


def classify(text: str) -> str:
    """Return one operator from OPERATORS or ``other``; deterministic and cheap."""
    value = " ".join(str(text).casefold().replace("’", "'").split())
    for name, pattern in _RULES[:3]:
        if re.search(pattern, value):
            return name
    value = _NEGATED.sub(" ", value)
    if re.search(_RULES[3][1], value):
        return "max_quantity"
    kinds = categories(value)
    if len(kinds) >= 2 and re.search(_PURCHASE, value):
        return "purchase_kit"
    if len(kinds) >= 2 and re.search(_CHECK, value):
        return "compatibility"
    for name, pattern in (("list_all", _LIST_ALL), ("fastest", _FASTEST), ("cheapest", _CHEAPEST),
                          ("compare", _COMPARE), ("documentation", _DOCUMENTATION)):
        if re.search(pattern, value):
            return name
    return UNKNOWN


def compatible(query_intent: str, plan_intent: str) -> bool:
    """Unknown operators do not block a candidate; known ones must agree."""
    return UNKNOWN in (query_intent, plan_intent) or query_intent == plan_intent
