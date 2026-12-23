"""Functional alternatives over shared catalog facts and source evidence.

No evaluation questions, expected answers or execution modes are read here.
The declared delays simulate service requests; no external service is contacted.
"""
from difflib import SequenceMatcher
from functools import wraps
import json
import re
from pathlib import Path
from threading import local
from time import sleep

from .catalog_terms import category_key
from .db import connect, rows


TOOL_RUNTIME_VERSION = "functional_integrations_v1"
FIXTURE_VERSION = "business_fixtures_v1"


def runtime_policy(local_ms: float = 20, integration_ms: float = 150) -> dict:
    return {"version": TOOL_RUNTIME_VERSION, "fixture_version": FIXTURE_VERSION,
            "catalog_groups": {"core": 12, "alternatives": 24, "unrelated": 20},
            "local_call_ms": local_ms, "integration_request_ms": integration_ms,
            "latency_scope": "local entry; integration entry and downstream data requests",
            "operations": "read-only", "context_fixtures": "synthetic",
            "delay_origin": "configured simulation, not measured external latency"}


def delay(milliseconds: float) -> None:
    if milliseconds:
        sleep(milliseconds / 1000)


def with_local_latency(item, milliseconds: float):
    original = item.func

    @wraps(original)
    def invoke(*args, **kwargs):
        delay(milliseconds)
        return original(*args, **kwargs)

    return item.model_copy(update={"func": invoke})


def page(records: list, limit: int = 20, offset: int = 0) -> list:
    return records[offset:offset + limit]


def text_matches(text: str, query: str | None) -> bool:
    return query is None or query.casefold() in text.casefold()


class SimulatedIntegrations:
    def __init__(self, database: Path, core_tools: list, latency_ms: float):
        self.database = database
        self.core_tools = {item.name: item for item in core_tools}
        self.latency_ms = latency_ms
        self.requests = local()

    def wait(self) -> None:
        self.requests.count = getattr(self.requests, "count", 0) + 1
        delay(self.latency_ms)

    def execute(self, operation: str, arguments: dict) -> dict:
        self.requests.count = 0
        self.wait()
        try:
            result = getattr(self, operation)(**arguments)
        except ValueError as error:
            result = {"error": "invalid_arguments", "message": str(error)}
        return {**result, "simulation": {"fixture_version": FIXTURE_VERSION,
                "service_requests": self.requests.count,
                "added_delay_ms": self.requests.count * self.latency_ms,
                "external_action_performed": False, "data_source": "shared SQLite catalog"}}

    def core(self, name: str, **arguments):
        # A remote adapter makes downstream data requests; batched core tools do not.
        self.wait()
        return self.core_tools[name].invoke(arguments, config={"callbacks": []})

    def query(self, sql: str, parameters=()) -> list[dict]:
        self.wait()
        with connect(self.database, readonly=True) as connection:
            return rows(connection, sql, parameters)

    def product(self, product_id: int) -> dict:
        result = self.core("get_product", product_id=product_id)
        if result.get("error"):
            raise ValueError(f"Unknown product_id={product_id}")
        return result

    def offer(self, offer_id: int) -> dict:
        result = self.core("get_offer", offer_id=offer_id)
        if result.get("error"):
            raise ValueError(f"Unknown offer_id={offer_id}")
        return result

    def all_products(self, category: str | None = None) -> list[dict]:
        records = self.query("SELECT p.*, c.name AS category_name FROM products p JOIN categories c ON c.id=p.category_id ORDER BY p.id")
        return [p for p in records if category is None or category_key(p["category_name"]) == category]

    def docs(self, product_ids: list[int]) -> list[dict]:
        return self.core("search_documentation", product_ids=product_ids, include_content=True, limit=50)

    def search_product_catalog(self, query_text, category_id=None, limit=20, offset=0):
        records = [p for p in self.all_products() if category_id is None or p["category_id"] == category_id]
        tokens = re.findall(r"\w+", query_text.casefold())
        matched = [p for p in records if all(t in json.dumps(p, ensure_ascii=False).casefold() for t in tokens)]
        if not matched:
            matched = self.core("search_products", query_text=query_text, category_id=category_id, limit=50)
        return {"products": page(matched, limit, offset), "total_matches": len(matched)}

    def lookup_product_by_model(self, model, manufacturer=None):
        return {"products": self.core("search_products", model=model, manufacturer=manufacturer, limit=50)}

    def resolve_product_identity(self, product_name, category_id=None):
        records = self.core("search_products", category_id=category_id, limit=50)
        name = product_name.casefold()
        candidates = [{"product_id": p["id"], "name": p["name"], "model": p["model"],
                       "score": max(SequenceMatcher(None, name, p["model"].casefold()).ratio(),
                                    SequenceMatcher(None, name, p["name"].casefold()).ratio())} for p in records]
        return {"candidates": sorted((p for p in candidates if p["score"] >= .45), key=lambda p: -p["score"])[:10],
                "method": "string similarity; confirm ambiguous candidates"}

    def get_product_spec_sheet(self, product_id, language="uk"):
        return {"product": self.product(product_id), "documents": self.core("list_product_documents", product_id=product_id),
                "language": "uk", "requested_language": language, "translated": False}

    def get_product_port_details(self, product_id, port_type=None):
        p = self.product(product_id)
        return {"product_id": product_id, "ports": [port for port in p["ports"] if text_matches(port["name"], port_type)]}

    def compare_product_specs(self, product_ids, include_ports=True):
        products = [self.product(pid) for pid in dict.fromkeys(product_ids)]
        if not include_ports:
            products = [{k: v for k, v in p.items() if k != "ports"} for p in products]
        return {"products": products, "selection_performed": False}

    def search_supplier_offers(self, product_id, currency=None, max_price_minor=None, quantity=1,
                              max_delivery_days=None, limit=20, offset=0):
        self.product(product_id)
        return self.core("search_offers", product_ids=[product_id], currency=currency, max_price_minor=max_price_minor,
                         quantity=quantity, max_delivery_days=max_delivery_days, limit=limit, offset=offset)

    def get_latest_product_prices(self, product_id, currency=None):
        return self.search_supplier_offers(product_id, currency=currency, limit=50)

    def get_lowest_price_offer(self, product_id, currency, quantity=1, max_delivery_days=None):
        found = self.search_supplier_offers(product_id, currency=currency, quantity=quantity, max_delivery_days=max_delivery_days, limit=1)
        return {"offer": next(iter(found.get("offers", [])), None)}

    def rank_offers_by_delivery(self, offer_ids, quantity=1, max_price_minor=None):
        offers = [self.offer(oid) for oid in dict.fromkeys(offer_ids)]
        by_currency = {}
        for o in offers:
            if o["stock"] >= quantity and (max_price_minor is None or o["price_minor"] <= max_price_minor):
                by_currency.setdefault(o["currency"], []).append(o)
        return {"offers_by_currency": {c: sorted(v, key=lambda o: (o["delivery_days"], o["price_minor"], o["id"])) for c, v in by_currency.items()},
                "note": "Prices in different currencies are not directly compared."}

    def get_offer_availability(self, offer_id, quantity=1):
        o = self.offer(offer_id)
        return {"offer_id": offer_id, "stock": o["stock"], "quantity": quantity,
                "available": o["stock"] >= quantity, "delivery_days": o["delivery_days"], "updated_at": o["updated_at"]}

    def verify_offer_price(self, offer_id, expected_price_minor=None, currency=None):
        o = self.offer(offer_id)
        return {"offer": o, "price_matches": None if expected_price_minor is None else o["price_minor"] == expected_price_minor,
                "currency_matches": None if currency is None else o["currency"] == currency}

    @staticmethod
    def power(p):
        values = [p["specs"].get("power_delivery_w")]
        for port in p["ports"]:
            values.extend(port["specs"].get(key) for key in ("power_delivery_input_w", "power_delivery_output_w"))
        return next((v for v in values if v is not None), None)

    @staticmethod
    def video(p):
        if "video_supported" in p["specs"]:
            return p["specs"]["video_supported"]
        return next((port["specs"]["displayport_alt_mode"] for port in p["ports"] if "displayport_alt_mode" in port["specs"]), None)

    @staticmethod
    def parse_requirements(text):
        normalized = text.casefold().replace("×", "x").replace("х", "x")
        result = {}
        for key, pattern in {
            "resolution": r"\b(\d{3,4}\s*x\s*\d{3,4})\b",
            "refresh_rate_hz": r"(\d+(?:\.\d+)?)\s*(?:hz|гц)\b",
            "power_w": r"(\d+(?:\.\d+)?)\s*(?:w|вт)\b",
            "ram_gb": r"(\d+)\s*(?:gb|гб)\s*ram\b",
            "storage_gb": r"ssd\s*(\d+)\s*(?:gb|гб)\b",
            "max_delivery_days": r"(?:за|до|within)\s*(\d+)\s*(?:дн|дні|днів|days)\b",
        }.items():
            match = re.search(pattern, normalized)
            if match:
                result[key] = match[1].replace(" ", "") if key == "resolution" else float(match[1])
        return result

    def connection(self, product_ids, requirements=None):
        products = [self.product(pid) for pid in dict.fromkeys(product_ids)]
        categories = {p["id"]: self.category(p) for p in products}
        limits, unknown = [], []
        requested = self.parse_requirements(requirements or "")
        docks = [p for p in products if categories[p["id"]] == "dock"]
        laptops = [p for p in products if categories[p["id"]] == "laptop"]
        monitors = [p for p in products if categories[p["id"]] == "monitor"]
        cables = [p for p in products if categories[p["id"]] == "accessory"]
        for laptop in laptops:
            if docks and self.video(laptop) is not True:
                (limits if self.video(laptop) is False else unknown).append({"product_id": laptop["id"], "condition": "USB-C DisplayPort Alt Mode"})
        if docks and len(monitors) > 1:
            unknown.append({"condition": "Multiple simultaneous displays are not verified by this simulator"})
        if not laptops or not docks:
            unknown.append({"condition": "A host and dock are required for a complete USB-C chain check"})
        if len(laptops) > 1 or len(docks) > 1:
            unknown.append({"condition": "Supply one host and one dock per connection chain"})
        for monitor in monitors:
            if requested.get("resolution") and monitor["resolution"] != requested["resolution"]:
                limits.append({"product_id": monitor["id"], "condition": "resolution"})
            if requested.get("refresh_rate_hz", 0) > (monitor["refresh_rate_hz"] or 0):
                limits.append({"product_id": monitor["id"], "condition": "refresh_rate_hz"})
        evidence = self.docs(product_ids)
        for dock in docks:
            sections = self.docs([dock["id"]])
            modes = [(m[1].replace(" ", ""), float(m[2])) for s in sections for m in re.finditer(
                r"(\d{3,4}\s*[x×]\s*\d{3,4})\s*(?:до|на)?\s*(\d+)\s*Hz", s["content"], re.IGNORECASE)]
            if requested.get("resolution") or requested.get("refresh_rate_hz"):
                if not modes:
                    unknown.append({"product_id": dock["id"], "condition": "documented display modes"})
                elif not any((not requested.get("resolution") or r == requested["resolution"]) and
                             h >= requested.get("refresh_rate_hz", 0) for r, h in modes):
                    limits.append({"product_id": dock["id"], "condition": "documented display modes", "modes": modes})
            requested_power = requested.get("power_w")
            if requested_power is not None:
                if self.power(dock) is None:
                    unknown.append({"product_id": dock["id"], "condition": "Power Delivery unconfirmed"})
                elif self.power(dock) < requested_power:
                    limits.append({"product_id": dock["id"], "condition": "Power Delivery", "max_w": self.power(dock)})
        for laptop in laptops:
            if requested.get("power_w") is not None:
                if self.power(laptop) is None:
                    unknown.append({"product_id": laptop["id"], "condition": "Power Delivery input unconfirmed"})
                elif self.power(laptop) == 0:
                    limits.append({"product_id": laptop["id"], "condition": "USB-C charging unsupported"})
                elif self.power(laptop) < requested["power_w"]:
                    limits.append({"product_id": laptop["id"], "condition": "Power Delivery input limit", "max_w": self.power(laptop)})
        for cable in cables:
            if "usb-c" in cable["name"].casefold():
                if self.video(cable) is not True:
                    unknown.append({"product_id": cable["id"], "condition": "video capability unconfirmed"})
                if requested.get("power_w") and self.power(cable) is None:
                    unknown.append({"product_id": cable["id"], "condition": "Power Delivery unconfirmed"})
                elif requested.get("power_w", 0) > (self.power(cable) or 0):
                    limits.append({"product_id": cable["id"], "condition": "Power Delivery", "max_w": self.power(cable)})
        if monitors and not docks:
            unknown.append({"condition": "Direct host-to-monitor mode is not verified"})
        return {"compatible": False if limits else None if unknown else True,
                "limitations": limits, "unverified": unknown, "parsed_requirements": requested,
                "evidence": evidence, "scope": "Catalog rules; omitted components and unparsed conditions require verification."}

    def category(self, p):
        found = self.query("SELECT name FROM categories WHERE id=?", (p["category_id"],))
        return category_key(found[0]["name"]) if found else None

    def check_device_compatibility(self, product_ids, requirements=None):
        return self.connection(product_ids, requirements)

    def check_display_mode_support(self, product_ids, resolution, refresh_rate_hz):
        return self.connection(product_ids, f"{resolution} {refresh_rate_hz} Hz")

    def check_power_delivery_support(self, source_product_id, target_product_id, required_power_w, cable_product_id=None):
        source, target = self.product(source_product_id), self.product(target_product_id)
        output = [p["specs"]["power_delivery_output_w"] for p in source["ports"] if "power_delivery_output_w" in p["specs"]]
        input_power = [p["specs"]["power_delivery_input_w"] for p in target["ports"] if "power_delivery_input_w" in p["specs"]]
        cable = self.product(cable_product_id) if cable_product_id else None
        capacities = [max(output) if output else None, max(input_power) if input_power else None]
        if cable:
            capacities.append(self.power(cable))
        known = all(v is not None for v in capacities)
        port_support = False if any(v is not None and v < required_power_w for v in capacities[:2]) else True if all(v is not None for v in capacities[:2]) else None
        return {"supported": False if any(v is not None and v < required_power_w for v in capacities) else True if known and cable else None,
                "port_power_supported": port_support,
                "source_output_w": max(output) if output else None, "target_input_w": max(input_power) if input_power else None,
                "cable_w": self.power(cable) if cable else None, "cable_verified": cable is not None,
                "required_power_w": required_power_w, "evidence": self.docs([source_product_id, target_product_id] + ([cable_product_id] if cable else []))}

    def find_compatible_docking_stations(self, laptop_product_id, monitor_product_id=None, required_power_w=None, limit=10):
        laptop = self.product(laptop_product_id)
        required_power_w = required_power_w if required_power_w is not None else self.power(laptop)
        candidates = []
        for dock in self.all_products("dock"):
            ids = [laptop_product_id, dock["id"]] + ([monitor_product_id] if monitor_product_id else [])
            check = self.connection(ids, f"{required_power_w} W" if required_power_w else None)
            if check["compatible"] is True:
                candidates.append({"product_id": dock["id"], "verification": check})
        return {"docks": candidates[:limit], "cables_not_selected": True}

    def find_compatible_cables(self, source_product_id, target_product_id, video_required=False, required_power_w=None, limit=10):
        source, target = self.product(source_product_id), self.product(target_product_id)
        if required_power_w and any(self.power(p) is not None and self.power(p) < required_power_w for p in (source, target)):
            return {"cables": [], "limitations": ["An endpoint cannot supply or accept the requested PD power."]}
        endpoint_names = {port["name"].casefold().split()[0] for p in (source, target) for port in p["ports"]}
        candidates = []
        for p in self.all_products("accessory"):
            usb_c = "usb-c" in p["name"].casefold()
            interface = "usb-c" if usb_c else "displayport" if "displayport" in p["specs"].get("standard", "").casefold() else None
            if interface is None or not all(any(interface in port["name"].casefold() for port in device["ports"]) for device in (source, target)):
                continue
            if usb_c and video_required and (self.video(self.product(p["id"])) is not True or self.video(source) is False or self.video(target) is False):
                continue
            if required_power_w and (p["specs"].get("power_delivery_w") or 0) < required_power_w:
                continue
            candidates.append({"product": p, "evidence": self.docs([p["id"]])})
        return {"cables": candidates[:limit], "endpoint_interfaces": sorted(endpoint_names)}

    def search_manufacturer_documents(self, product_id, query_text=None, limit=20, offset=0):
        documents = self.core("list_product_documents", product_id=product_id, limit=50)
        if query_text:
            sections = self.core("search_documentation", query_text=query_text, product_ids=[product_id], limit=50)
            ids = {s["document_id"] for s in sections}
            documents = [d for d in documents if d["id"] in ids or text_matches(d["title"], query_text)]
        return {"documents": page(documents, limit, offset)}

    def get_product_manual(self, product_id, language="uk", document_type="manual"):
        documents = self.core("list_product_documents", product_id=product_id, limit=50)
        sections = self.docs([product_id])
        return {"documents": documents, "sections": [{k: v for k, v in s.items() if k not in ("content", "excerpt")} for s in sections],
                "language": "uk", "requested_language": language, "document_type": document_type, "translated": False}

    def search_document_sections(self, query_text, product_id=None, document_id=None, limit=20, offset=0):
        sections = self.core("search_documentation", query_text=query_text,
                             product_ids=[product_id] if product_id else None, limit=50)
        return {"sections": page([s for s in sections if document_id is None or s["document_id"] == document_id], limit, offset)}

    def read_document_excerpt(self, section_id, max_characters=3000):
        section = self.core("read_document_section", section_id=section_id)
        if section.get("error"):
            return section
        content = section.pop("content")
        return {**section, "content": content[:max_characters], "truncated": len(content) > max_characters}

    def estimate_purchase_total(self, items, currency, include_shipping=False):
        order = self.core("calculate_order", items=[item.model_dump() for item in items])
        totals = order["totals_minor_by_currency"]
        matches = not (set(totals) - {currency})
        return {"order": order, "currency": currency,
                "total_minor": totals.get(currency, 0) if order["complete"] and matches else None,
                "error": "currency_mismatch_no_conversion" if not matches else "incomplete_order" if not order["complete"] else None,
                "shipping": "No separate charge added; see offer terms." if include_shipping else "not added"}

    def validate_order_budget(self, items, budget_minor, currency, max_delivery_days=None):
        return self.core("check_budget", items=[item.model_dump() for item in items], budget_minor=budget_minor,
                         currency=currency, max_delivery_days=max_delivery_days)

    def optimize_bundle_cost(self, product_ids, quantity, currency, budget_minor=None, max_delivery_days=None):
        ids = list(dict.fromkeys(product_ids))
        chosen, missing = [], []
        for pid in ids:
            found = self.get_lowest_price_offer(pid, currency, quantity, max_delivery_days)["offer"]
            if found:
                chosen.append({"offer_id": found["id"], "quantity": quantity})
            else:
                missing.append(pid)
        if missing:
            return {"complete": False, "missing_product_ids": missing, "items": chosen, "total_minor": None}
        order = self.core("calculate_order", items=chosen, max_delivery_days=max_delivery_days)
        total = order["totals_minor_by_currency"].get(currency, 0)
        return {"complete": True, "items": chosen, "order": order, "total_minor": total,
                "within_budget": None if budget_minor is None else total <= budget_minor,
                "scope": "One offer per component; no split-stock or volume discounts."}
