import re
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from .catalog_terms import category_term
from .db import connect, rows
from .context_tools import build_context_tools
from .integration_tools import build_integration_tools
from .importer import Currency, ID, NonNegative, Positive, Record
from .simulated_integrations import SimulatedIntegrations, with_local_latency

Limit = Annotated[int, Field(strict=True, ge=1, le=50)]
IDs = Annotated[list[ID], Field(min_length=1, max_length=20)]
Query = Annotated[str, Field(min_length=1, max_length=200)]
Measurement = Annotated[float, Field(gt=0, allow_inf_nan=False)]

class OrderItem(Record):
    offer_id: ID
    quantity: Positive


Items = Annotated[list[OrderItem], Field(min_length=1, max_length=50)]


def documentation_terms(text: str) -> list[str]:
    # Match query units to the spelling indexed by unicode61 (65 W, 75 Hz).
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*(hz|гц|w|вт)\b",
                  lambda match: match[1] + " " + ("Hz" if match[2].casefold() in ("hz", "гц") else "W"),
                  text, flags=re.IGNORECASE)
    return re.findall(r"\w+", text.replace("×", "x"), flags=re.UNICODE)


def money(minor: int | None, currency: str | None) -> str | None:
    """Format minor units programmatically, e.g. 280000 UAH -> '2 800,00 UAH'.

    Tools keep exact integer *_minor fields; the display value removes the
    need for the model to convert units itself (failure E13-2: 28 vs 2 800).
    """
    if minor is None or currency is None:
        return None
    sign = "-" if minor < 0 else ""
    major, cents = divmod(abs(int(minor)), 100)
    return f"{sign}{major:,}".replace(",", " ") + f",{cents:02d} {currency}"


def with_display(offer: dict) -> dict:
    if "price_minor" in offer and "currency" in offer:
        return {**offer, "price_display": money(offer["price_minor"], offer["currency"])}
    return offer


def tool_catalog(tools) -> list[dict]:
    """Descriptions and argument schemas used for cache identity and the run manifest."""
    return [{"name": item.name, "description": item.description,
             "arguments": item.args_schema.model_json_schema()} for item in tools]


def calculate(connection, items: list[OrderItem], max_delivery_days: int | None) -> dict:
    # Merge repeated offers before checking stock, otherwise stock could be overstated.
    quantities: dict[int, int] = {}
    for item in items:
        quantities[item.offer_id] = quantities.get(item.offer_id, 0) + item.quantity
    lines, missing, totals = [], [], {}
    for offer_id, quantity in quantities.items():
        found = rows(connection, "SELECT * FROM offers WHERE id=?", (offer_id,))
        if not found:
            missing.append(offer_id)
            continue
        offer = found[0]
        subtotal = offer["price_minor"] * quantity
        currency = offer["currency"]
        totals[currency] = totals.get(currency, 0) + subtotal
        lines.append({**with_display(offer), "quantity": quantity, "subtotal_minor": subtotal,
                      "subtotal_display": money(subtotal, currency),
                      "stock_ok": offer["stock"] >= quantity,
                      "delivery_ok": max_delivery_days is None or offer["delivery_days"] <= max_delivery_days})
    complete = not missing
    return {
        "lines": lines,
        "missing_offer_ids": missing,
        "complete": complete,
        "totals_minor_by_currency": totals,
        "totals_display_by_currency": {code: money(value, code) for code, value in totals.items()},
        "max_delivery_days": max((line["delivery_days"] for line in lines), default=None),
        "fulfillable": complete and all(line["stock_ok"] and line["delivery_ok"] for line in lines),
        "note": "Суми окремо за валютами; лише ціни пропозицій, без додаткових витрат доставки.",
    }


def build_tools(database: Path, *, local_latency_ms: float = 20, integration_latency_ms: float = 150) -> list:
    """Bind 12 catalog tools, 24 functional alternatives and 20 unrelated tools.

    Delays depend only on the operation, never on the execution mode or query ID.
    All data operations are read-only; no external service is contacted.
    """

    def query(sql, parameters=()):
        with connect(database, readonly=True) as connection:
            return rows(connection, sql, parameters)

    @tool
    def list_categories(limit: Limit = 50, offset: NonNegative = 0) -> list[dict]:
        """Перелічити категорії обладнання; offset дозволяє отримати наступну сторінку."""
        return query("SELECT * FROM categories ORDER BY id LIMIT ? OFFSET ?", (limit, offset))

    @tool
    def search_products(
        query_text: Query | None = None, category_id: ID | None = None,
        manufacturer: Query | None = None, model: Query | None = None,
        min_ram_gb: Positive | None = None, min_storage_gb: Positive | None = None,
        min_diagonal_inches: Measurement | None = None, max_diagonal_inches: Measurement | None = None,
        resolution: Query | None = None, min_refresh_rate_hz: Measurement | None = None,
        limit: Limit = 20, offset: NonNegative = 0,
    ) -> list[dict]:
        """Знайти продукти за назвою, категорією та характеристиками.

        query_text — буквальний пошук назви, виробника або моделі. Якщо весь
        текст є назвою категорії або відомим синонімом (ноутбук/ноутбуки,
        монітор/монітори, док-станція/док-станції), також шукає в цій категорії.
        Інші фільтри, limit та offset застосовуються до всіх результатів.
        Для іншої назви категорії отримай category_id через list_categories.
        """
        conditions, parameters = [], []
        if query_text is not None:
            # instr treats user input literally, including SQL wildcard characters.
            text_condition = "instr(lower(name || ' ' || manufacturer || ' ' || model), lower(?)) > 0"
            parameters.append(query_text)
            matched_categories = [category["id"] for category in query("SELECT id, name FROM categories")
                                  if category_term(category["name"]) == category_term(query_text)]
            if matched_categories:
                placeholders = ", ".join("?" for _ in matched_categories)
                text_condition = f"({text_condition} OR category_id IN ({placeholders}))"
                parameters.extend(matched_categories)
            conditions.append(text_condition)
        for column, operator, value in (
            ("category_id", "=", category_id), ("manufacturer", "=", manufacturer),
            ("model", "=", model), ("ram_gb", ">=", min_ram_gb),
            ("storage_gb", ">=", min_storage_gb), ("diagonal_inches", ">=", min_diagonal_inches),
            ("diagonal_inches", "<=", max_diagonal_inches), ("resolution", "=", resolution),
            ("refresh_rate_hz", ">=", min_refresh_rate_hz),
        ):
            if value is not None:
                conditions.append(f"{column} {operator} ?")
                parameters.append(value)
        where = " AND ".join(conditions) or "1=1"
        return query(f"SELECT * FROM products WHERE {where} ORDER BY id LIMIT ? OFFSET ?",
                     [*parameters, limit, offset])

    @tool
    def get_product(product_id: ID) -> dict:
        """Отримати повні характеристики й порти продукту за ID."""
        products = query("SELECT * FROM products WHERE id=?", (product_id,))
        if not products:
            return {"error": "product_not_found", "product_id": product_id}
        return {**products[0], "ports": query("SELECT * FROM ports WHERE product_id=? ORDER BY name", (product_id,))}

    @tool
    def compare_products(product_ids: IDs) -> dict:
        """Показати характеристики кількох продуктів поруч, без вибору переможця."""
        # Internal lookups are part of this tool, not extra agent-issued calls.
        return {"products": [get_product.func(product_id=product_id) for product_id in dict.fromkeys(product_ids)]}

    @tool
    def list_suppliers(limit: Limit = 50, offset: NonNegative = 0) -> list[dict]:
        """Перелічити доступних постачальників."""
        return query("SELECT * FROM suppliers ORDER BY id LIMIT ? OFFSET ?", (limit, offset))

    @tool
    def search_offers(
        product_ids: IDs | None = None, supplier_id: ID | None = None,
        currency: Currency | None = None, max_price_minor: NonNegative | None = None,
        quantity: Positive = 1, max_delivery_days: NonNegative | None = None,
        limit: Limit = 20, offset: NonNegative = 0,
    ) -> dict:
        """Знайти пропозиції за продуктами, валютою, ціною за одиницю, залишком і строком доставки."""
        if max_price_minor is not None and currency is None:
            return {"error": "currency_required_for_price_filter"}
        conditions, parameters = ["stock >= ?"], [quantity]
        if product_ids:
            conditions.append(f"product_id IN ({', '.join('?' for _ in product_ids)})")
            parameters.extend(product_ids)
        for column, operator, value in (
            ("supplier_id", "=", supplier_id), ("currency", "=", currency),
            ("price_minor", "<=", max_price_minor), ("delivery_days", "<=", max_delivery_days),
        ):
            if value is not None:
                conditions.append(f"{column} {operator} ?")
                parameters.append(value)
        return {"offers": [with_display(offer) for offer in query(
            f"SELECT * FROM offers WHERE {' AND '.join(conditions)} "
            "ORDER BY currency, price_minor, id LIMIT ? OFFSET ?", [*parameters, limit, offset]
        )]}

    @tool
    def get_offer(offer_id: ID) -> dict:
        """Отримати повні умови пропозиції, ціну, валюту, залишок і дату актуальності."""
        offers = query("SELECT * FROM offers WHERE id=?", (offer_id,))
        return with_display(offers[0]) if offers else {"error": "offer_not_found", "offer_id": offer_id}

    @tool
    def list_product_documents(product_id: ID, limit: Limit = 20, offset: NonNegative = 0) -> list[dict]:
        """Перелічити документи продукту з версією джерела."""
        return query(
            "SELECT d.* FROM documents d JOIN document_products dp ON d.id=dp.document_id "
            "WHERE dp.product_id=? ORDER BY d.id LIMIT ? OFFSET ?", (product_id, limit, offset)
        )

    @tool
    def search_documentation(query_text: Query | None = None, product_ids: IDs | None = None,
                             limit: Limit = 10, offset: NonNegative = 0,
                             include_content: bool = False) -> list[dict]:
        """Знайти розділи документації; include_content=true повертає повний текст із ID джерел.

        Без query_text перелічує розділи для product_ids або всі розділи.
        З query_text усі слова обов'язкові; 65W/65 W/65Вт та 75Hz/75 Гц еквівалентні.
        Порожній пошук: скороти query_text або прибери його, зберігши product_ids.
        """
        # Quote terms rather than exposing FTS operators or its parser to arbitrary input.
        terms = documentation_terms(query_text) if query_text is not None else []
        if query_text is not None and not terms:
            return []
        parameters = []
        if terms:
            parameters.append(" AND ".join('"' + term + '"' for term in terms))
        product_filter = ""
        if product_ids:
            product_filter = (
                " AND EXISTS (SELECT 1 FROM document_products dp WHERE dp.document_id=d.id "
                f"AND dp.product_id IN ({', '.join('?' for _ in product_ids)}))"
            )
            parameters.extend(product_ids)
        source = ("sections_fts JOIN sections s ON s.id=sections_fts.rowid" if terms else "sections s")
        condition = "sections_fts MATCH ?" if terms else "1=1"
        excerpt = "snippet(sections_fts, 1, '[', ']', '…', 40)" if terms else "substr(s.content, 1, 240)"
        order = "bm25(sections_fts), s.id" if terms else "s.id"
        content = ", s.content" if include_content else ""
        return query(
            "SELECT s.id AS section_id, s.document_id, s.heading, d.title, d.source_url, "
            f"d.source_version, d.updated_at, {excerpt} AS excerpt{content} "
            f"FROM {source} JOIN documents d ON d.id=s.document_id WHERE {condition}"
            + product_filter + f" ORDER BY {order} LIMIT ? OFFSET ?",
            [*parameters, limit, offset],
        )

    @tool
    def read_document_section(section_id: ID) -> dict:
        """Прочитати повний розділ документа та отримати посилання й версію джерела."""
        sections = query(
            "SELECT s.*, d.title AS document_title, d.source_url, d.source_version, d.updated_at "
            "FROM sections s JOIN documents d ON d.id=s.document_id WHERE s.id=?", (section_id,)
        )
        return sections[0] if sections else {"error": "section_not_found", "section_id": section_id}

    @tool
    def calculate_order(items: Items, max_delivery_days: NonNegative | None = None) -> dict:
        """Обчислити вартість позицій за offer_id й кількістю; перевірити залишки й доставку."""
        with connect(database, readonly=True) as connection:
            return calculate(connection, items, max_delivery_days)

    @tool
    def check_budget(items: Items, budget_minor: NonNegative, currency: Currency,
                     max_delivery_days: NonNegative | None = None) -> dict:
        """Перерахувати замовлення з бази та зіставити з бюджетом в одній валюті."""
        with connect(database, readonly=True) as connection:
            order = calculate(connection, items, max_delivery_days)
        totals = order["totals_minor_by_currency"]
        if not order["complete"]:
            return {"order": order, "within_budget": None, "error": "incomplete_order"}
        if set(totals) != {currency}:
            return {"order": order, "within_budget": None, "error": "currency_mismatch_no_conversion"}
        total = totals[currency]
        return {"order": order, "budget_minor": budget_minor, "currency": currency,
                "within_budget": total <= budget_minor, "remaining_minor": budget_minor - total,
                "budget_display": money(budget_minor, currency), "total_display": money(total, currency),
                "remaining_display": money(budget_minor - total, currency)}

    core = [list_categories, search_products, get_product, compare_products, list_suppliers,
            search_offers, get_offer, list_product_documents, search_documentation,
            read_document_section, calculate_order, check_budget]
    integrations = SimulatedIntegrations(database, core, integration_latency_ms)
    alternatives = build_integration_tools(integrations)
    return [*[with_local_latency(item, local_latency_ms) for item in core], *alternatives,
            *build_context_tools(integration_latency_ms)]
