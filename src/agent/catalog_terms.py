"""Explicit category aliases shared by product search and plan cache checks."""

CATEGORY_TERMS = {
    "laptop": frozenset({"ноутбук", "ноутбуки", "laptop", "laptops"}),
    "monitor": frozenset({"монітор", "монітори", "monitor", "monitors"}),
    "dock": frozenset({"док-станція", "док-станції", "dock", "docks", "docking station", "docking stations"}),
    "accessory": frozenset({"аксесуар", "аксесуари", "accessory", "accessories"}),
}


def category_key(text: str) -> str | None:
    normalized = " ".join(text.casefold().split())
    return next((key for key, terms in CATEGORY_TERMS.items() if normalized in terms), None)


def category_term(text: str) -> str:
    return category_key(text) or " ".join(text.casefold().split())
