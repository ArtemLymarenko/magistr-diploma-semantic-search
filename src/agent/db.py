import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL REFERENCES categories(id),
    name TEXT NOT NULL, manufacturer TEXT NOT NULL, model TEXT NOT NULL,
    ram_gb INTEGER CHECK(ram_gb > 0), storage_gb INTEGER CHECK(storage_gb > 0),
    diagonal_inches REAL CHECK(diagonal_inches > 0), resolution TEXT,
    refresh_rate_hz REAL CHECK(refresh_rate_hz > 0),
    specs_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(specs_json))
);
CREATE INDEX IF NOT EXISTS products_filters ON products(category_id, manufacturer, model);
CREATE TABLE IF NOT EXISTS ports (
    product_id INTEGER NOT NULL REFERENCES products(id),
    name TEXT NOT NULL, count INTEGER NOT NULL CHECK(count > 0),
    specs_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(specs_json)),
    PRIMARY KEY(product_id, name)
);
CREATE TABLE IF NOT EXISTS suppliers (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, website TEXT
);
CREATE TABLE IF NOT EXISTS offers (
    id INTEGER PRIMARY KEY, product_id INTEGER NOT NULL REFERENCES products(id),
    supplier_id INTEGER NOT NULL REFERENCES suppliers(id),
    price_minor INTEGER NOT NULL CHECK(price_minor >= 0),
    currency TEXT NOT NULL CHECK(length(currency) = 3 AND currency = upper(currency)),
    stock INTEGER NOT NULL CHECK(stock >= 0),
    delivery_days INTEGER NOT NULL CHECK(delivery_days >= 0),
    url TEXT, terms TEXT, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS offers_products ON offers(product_id, currency, price_minor);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, source_url TEXT NOT NULL,
    source_version TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document_products (
    document_id INTEGER NOT NULL REFERENCES documents(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    PRIMARY KEY(document_id, product_id)
);
CREATE TABLE IF NOT EXISTS sections (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    heading TEXT NOT NULL, content TEXT NOT NULL CHECK(length(content) <= 20000)
);
CREATE VIRTUAL TABLE IF NOT EXISTS sections_fts USING fts5(
    heading, content, content='sections', content_rowid='id', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS sections_ai AFTER INSERT ON sections BEGIN
    INSERT INTO sections_fts(rowid, heading, content) VALUES(new.id, new.heading, new.content);
END;
CREATE TRIGGER IF NOT EXISTS sections_ad AFTER DELETE ON sections BEGIN
    INSERT INTO sections_fts(sections_fts, rowid, heading, content)
    VALUES('delete', old.id, old.heading, old.content);
END;
CREATE TRIGGER IF NOT EXISTS sections_au AFTER UPDATE ON sections BEGIN
    INSERT INTO sections_fts(sections_fts, rowid, heading, content)
    VALUES('delete', old.id, old.heading, old.content);
    INSERT INTO sections_fts(rowid, heading, content) VALUES(new.id, new.heading, new.content);
END;
"""


@contextmanager
def connect(path: Path, *, readonly: bool = False):
    if not path.is_file():
        raise ValueError("Бази немає. Спочатку виконайте init-db.")
    uri = path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rw")
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA)


def rows(connection, sql: str, parameters=()) -> list[dict]:
    result = []
    for row in connection.execute(sql, parameters):
        record = dict(row)
        if "specs_json" in record:
            record["specs"] = json.loads(record.pop("specs_json"))
        result.append(record)
    return result
