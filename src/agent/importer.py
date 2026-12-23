import json
import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from .db import connect

ID = Annotated[int, Field(strict=True, gt=0)]
Positive = Annotated[int, Field(strict=True, gt=0)]
NonNegative = Annotated[int, Field(strict=True, ge=0)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Category(Record):
    id: ID
    name: Text


class Port(Record):
    name: Text
    count: Positive
    specs: dict[str, JsonValue] = Field(default_factory=dict)


class Product(Record):
    id: ID
    category_id: ID
    name: Text
    manufacturer: Text
    model: Text
    ram_gb: Positive | None = None
    storage_gb: Positive | None = None
    diagonal_inches: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    resolution: Text | None = None
    refresh_rate_hz: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    specs: dict[str, JsonValue] = Field(default_factory=dict)
    ports: list[Port] = Field(default_factory=list, max_length=100)


class Supplier(Record):
    id: ID
    name: Text
    website: Text | None = None


class Offer(Record):
    id: ID
    product_id: ID
    supplier_id: ID
    price_minor: NonNegative
    currency: Currency
    stock: NonNegative
    delivery_days: NonNegative
    url: Text | None = None
    terms: Text | None = None
    updated_at: Text


class Catalog(Record):
    categories: list[Category] = Field(default_factory=list)
    products: list[Product] = Field(default_factory=list)
    suppliers: list[Supplier] = Field(default_factory=list)
    offers: list[Offer] = Field(default_factory=list)


class Document(Record):
    id: ID
    title: Text
    source_url: Text
    source_version: Text
    updated_at: Text
    product_ids: list[ID] = Field(min_length=1, max_length=100)


def upsert(connection, table: str, record: dict) -> None:
    # Table and column names originate only from our validated models.
    columns = list(record)
    updates = ", ".join(f"{column}=excluded.{column}" for column in columns if column != "id")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)}) "
        f"ON CONFLICT(id) DO UPDATE SET {updates}", list(record.values())
    )


def import_data(path: Path, database: Path) -> dict:
    catalog = Catalog.model_validate_json(path.read_text(encoding="utf-8"))
    with connect(database) as connection:
        for table in ("categories", "products", "suppliers", "offers"):
            for item in getattr(catalog, table):
                record = item.model_dump()
                if table == "products":
                    ports = record.pop("ports")
                    record["specs_json"] = json.dumps(record.pop("specs"), ensure_ascii=False)
                    upsert(connection, table, record)
                    connection.execute("DELETE FROM ports WHERE product_id=?", (item.id,))
                    for port in ports:
                        connection.execute(
                            "INSERT INTO ports VALUES (?, ?, ?, ?)",
                            (item.id, port["name"], port["count"], json.dumps(port["specs"], ensure_ascii=False)),
                        )
                else:
                    upsert(connection, table, record)
    return {table: len(getattr(catalog, table)) for table in ("categories", "products", "suppliers", "offers")}


def parse_document(path: Path) -> tuple[Document, list[tuple[int, str, str]]]:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"\A```json\s*\n(.*?)\n```\s*\n", text, re.DOTALL)
    if not match:
        raise ValueError(f"{path}: документ має починатися JSON-блоком метаданих.")
    metadata = Document.model_validate_json(match.group(1))
    body = text[match.end():]
    # Explicit section IDs stay stable when headings or order change.
    markers = list(re.finditer(r"^## (.+?) \{#section-([1-9][0-9]*)\}\s*$", body, re.MULTILINE))
    if not markers or body[:markers[0].start()].strip():
        raise ValueError(f"{path}: використовуйте розділи '## Назва {{#section-ID}}'.")
    sections = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
        content = body[marker.end():end].strip()
        if not content or len(content) > 20000:
            raise ValueError(f"{path}: розділ має містити від 1 до 20000 символів.")
        sections.append((int(marker.group(2)), marker.group(1), content))
    return metadata, sections


def import_documents(path: Path, database: Path) -> dict:
    files = sorted(path.rglob("*.md")) if path.is_dir() else [path]
    parsed = [parse_document(file) for file in files]
    with connect(database) as connection:
        for metadata, sections in parsed:
            record = metadata.model_dump()
            product_ids = record.pop("product_ids")
            upsert(connection, "documents", record)
            connection.execute("DELETE FROM document_products WHERE document_id=?", (metadata.id,))
            for product_id in product_ids:
                connection.execute("INSERT INTO document_products VALUES (?, ?)", (metadata.id, product_id))
            connection.execute("DELETE FROM sections WHERE document_id=?", (metadata.id,))
            for section_id, heading, content in sections:
                connection.execute("INSERT INTO sections VALUES (?, ?, ?, ?)",
                                   (section_id, metadata.id, heading, content))
    return {"documents": len(parsed), "sections": sum(len(sections) for _, sections in parsed)}
