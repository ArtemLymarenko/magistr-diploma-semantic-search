"""Twenty-four typed alternatives over the same SQLite catalog as the core tools."""
from typing import Annotated, Literal

from langchain_core.tools import tool
from pydantic import Field

from .importer import Currency, ID, NonNegative, Positive, Record

Text = Annotated[str, Field(min_length=1, max_length=200)]
LongText = Annotated[str, Field(min_length=1, max_length=5000)]
Limit = Annotated[int, Field(strict=True, ge=1, le=50)]
IDs = Annotated[list[ID], Field(min_length=1, max_length=20)]
Measurement = Annotated[float, Field(gt=0, allow_inf_nan=False)]
ComparisonIDs = Annotated[list[ID], Field(min_length=2, max_length=20)]


class QuoteItem(Record):
    offer_id: ID
    quantity: Positive


Items = Annotated[list[QuoteItem], Field(min_length=1, max_length=50)]


def build_integration_tools(integrations) -> list:
    """Bind the complete alternative catalog; no tool depends on agent mode."""
    @tool
    def search_product_catalog(query_text: Text, category_id: ID | None = None,
                               limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Буквальний пошук товарів за словами назви, моделі або категорією.

        Повертає product_id, категорію й короткі характеристики знайдених товарів.
        """
        return integrations.execute("search_product_catalog", {"query_text": query_text, "category_id": category_id, "limit": limit, "offset": offset})

    @tool
    def lookup_product_by_model(model: Text, manufacturer: Text | None = None) -> dict:
        """Знайти картку товару за точною назвою моделі та необов'язковим виробником.

        Повертає product_id, повну назву та основні характеристики моделі.
        """
        return integrations.execute("lookup_product_by_model", {"model": model, "manufacturer": manufacturer})

    @tool
    def resolve_product_identity(product_name: Text, category_id: ID | None = None) -> dict:
        """Зіставити скорочену чи неформальну назву товару з моделями каталогу.

        Повертає кандидатів із product_id, канонічними назвами й оцінкою відповідності.
        """
        return integrations.execute("resolve_product_identity", {"product_name": product_name, "category_id": category_id})

    @tool
    def get_product_spec_sheet(product_id: ID, language: Text = 'uk') -> dict:
        """Отримати структурований паспорт характеристик товару мовою наявного джерела.

        Містить пам'ять, накопичувач, дисплей, інтерфейси та посилання на джерела специфікацій.
        """
        return integrations.execute("get_product_spec_sheet", {"product_id": product_id, "language": language})

    @tool
    def get_product_port_details(product_id: ID, port_type: Text | None = None) -> dict:
        """Отримати перелік портів товару та підтримувані функції кожного інтерфейсу.

        port_type фільтрує USB-C, HDMI, DisplayPort або інший інтерфейс; повертає відеорежими й живлення.
        """
        return integrations.execute("get_product_port_details", {"product_id": product_id, "port_type": port_type})

    @tool
    def compare_product_specs(product_ids: ComparisonIDs, include_ports: bool = True) -> dict:
        """Порівняти характеристики моделей: RAM, SSD, екран, інтерфейси та живлення.

        Повертає характеристики поруч; include_ports додає деталі портів.
        """
        return integrations.execute("compare_product_specs", {"product_ids": product_ids, "include_ports": include_ports})

    @tool
    def search_supplier_offers(product_id: ID, currency: Currency | None = None,
                                max_price_minor: NonNegative | None = None, quantity: Positive = 1,
                                max_delivery_days: NonNegative | None = None,
                                limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Знайти пропозиції постачальників товару за ціною, валютою, кількістю та строком доставки.

        Повертає offer_id, supplier_id, ціну в мінорних одиницях, залишок і доставку в днях.
        """
        return integrations.execute("search_supplier_offers", {"product_id": product_id, "currency": currency, "max_price_minor": max_price_minor, "quantity": quantity, "max_delivery_days": max_delivery_days, "limit": limit, "offset": offset})

    @tool
    def get_latest_product_prices(product_id: ID, currency: Currency | None = None) -> dict:
        """Отримати останні ціни товару від підключених постачальників із часом оновлення.

        Кожна ціна містить offer_id, supplier_id, валюту та значення в мінорних одиницях.
        """
        return integrations.execute("get_latest_product_prices", {"product_id": product_id, "currency": currency})

    @tool
    def get_lowest_price_offer(product_id: ID, currency: Currency, quantity: Positive = 1,
                               max_delivery_days: NonNegative | None = None) -> dict:
        """Вибрати найдешевшу доступну пропозицію товару в заданій валюті.

        Враховує потрібну кількість і обмеження доставки; повертає offer_id, ціну та постачальника.
        """
        return integrations.execute("get_lowest_price_offer", {"product_id": product_id, "currency": currency, "quantity": quantity, "max_delivery_days": max_delivery_days})

    @tool
    def rank_offers_by_delivery(offer_ids: IDs, quantity: Positive = 1,
                                max_price_minor: NonNegative | None = None) -> dict:
        """Ранжувати пропозиції за найкоротшим строком доставки з урахуванням залишку.

        max_price_minor обмежує ціну одиниці; за однакового строку перевага нижчій ціні в межах валюти.
        """
        return integrations.execute("rank_offers_by_delivery", {"offer_ids": offer_ids, "quantity": quantity, "max_price_minor": max_price_minor})

    @tool
    def get_offer_availability(offer_id: ID, quantity: Positive = 1) -> dict:
        """Перевірити доступний залишок пропозиції та можливість поставити потрібну кількість.

        Повертає залишок, строк доставки та час останнього підтвердження доступності.
        """
        return integrations.execute("get_offer_availability", {"offer_id": offer_id, "quantity": quantity})

    @tool
    def verify_offer_price(offer_id: ID, expected_price_minor: NonNegative | None = None,
                           currency: Currency | None = None) -> dict:
        """Підтвердити поточну ціну пропозиції у постачальника та її валюту.

        expected_price_minor дозволяє перевірити, чи змінилася ціна від попереднього значення.
        """
        return integrations.execute("verify_offer_price", {"offer_id": offer_id, "expected_price_minor": expected_price_minor, "currency": currency})

    @tool
    def check_device_compatibility(product_ids: ComparisonIDs, requirements: LongText | None = None) -> dict:
        """Перевірити сумісність кількох пристроїв за інтерфейсами та вимогами сценарію.

        Перевіряє USB-C відео, відомі режими й PD; повертає обмеження та джерела. Інші вимоги перевіряються окремо.
        """
        return integrations.execute("check_device_compatibility", {"product_ids": product_ids, "requirements": requirements})

    @tool
    def check_display_mode_support(product_ids: IDs, resolution: Text,
                                    refresh_rate_hz: Measurement) -> dict:
        """Перевірити підтримку роздільності та частоти в ланцюжку ноутбук, док, монітор, кабелі.

        product_ids задає компоненти з'єднання; повертає підтримку режиму й вузол, що його обмежує.
        """
        return integrations.execute("check_display_mode_support", {"product_ids": product_ids, "resolution": resolution, "refresh_rate_hz": refresh_rate_hz})

    @tool
    def check_power_delivery_support(source_product_id: ID, target_product_id: ID,
                                      required_power_w: Measurement, cable_product_id: ID | None = None) -> dict:
        """Перевірити, чи забезпечує з'єднання потрібну потужність USB Power Delivery.

        Враховує джерело, пристрій і необов'язковий кабель; повертає межі потужності й джерела.
        """
        return integrations.execute("check_power_delivery_support", {"source_product_id": source_product_id, "target_product_id": target_product_id, "required_power_w": required_power_w, "cable_product_id": cable_product_id})

    @tool
    def find_compatible_docking_stations(laptop_product_id: ID, monitor_product_id: ID | None = None,
                                         required_power_w: Measurement | None = None, limit: Limit = 10) -> dict:
        """Підібрати док-станції для ноутбука з урахуванням монітора та потрібного живлення.

        Повертає product_id доків та джерела. Кабелі не підбирає; потрібний режим монітора перевіряється окремо.
        """
        return integrations.execute("find_compatible_docking_stations", {"laptop_product_id": laptop_product_id, "monitor_product_id": monitor_product_id, "required_power_w": required_power_w, "limit": limit})

    @tool
    def find_compatible_cables(source_product_id: ID, target_product_id: ID,
                               video_required: bool = False, required_power_w: Measurement | None = None,
                               limit: Limit = 10) -> dict:
        """Підібрати кабелі між пристроями для передавання даних, відео та потрібного живлення.

        Повертає product_id кабелів, довжини, інтерфейси й підтверджені функції.
        """
        return integrations.execute("find_compatible_cables", {"source_product_id": source_product_id, "target_product_id": target_product_id, "video_required": video_required, "required_power_w": required_power_w, "limit": limit})

    @tool
    def search_manufacturer_documents(product_id: ID, query_text: Text | None = None,
                                       limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Знайти документацію виробника для товару: посібники, специфікації та таблиці сумісності.

        Повертає document_id, назву, версію та посилання на документ; query_text уточнює тему пошуку.
        """
        return integrations.execute("search_manufacturer_documents", {"product_id": product_id, "query_text": query_text, "limit": limit, "offset": offset})

    @tool
    def get_product_manual(product_id: ID, language: Text = 'uk',
                            document_type: Literal['manual', 'specification', 'quick_start'] = 'manual') -> dict:
        """Отримати наявну документацію моделі та перелік її розділів, без перекладу.

        Повертає document_id, зміст і доступні розділи документа для подальшого читання.
        """
        return integrations.execute("get_product_manual", {"product_id": product_id, "language": language, "document_type": document_type})

    @tool
    def search_document_sections(query_text: Text, product_id: ID | None = None,
                                  document_id: ID | None = None, limit: Limit = 20,
                                  offset: NonNegative = 0) -> dict:
        """Знайти розділи документації за текстом про інтерфейси, сумісність чи технічні обмеження.

        Повертає section_id, document_id, заголовок і фрагмент кожного збігу.
        """
        return integrations.execute("search_document_sections", {"query_text": query_text, "product_id": product_id, "document_id": document_id, "limit": limit, "offset": offset})

    @tool
    def read_document_excerpt(section_id: ID,
                               max_characters: Annotated[int, Field(strict=True, ge=200, le=10000)] = 3000) -> dict:
        """Прочитати текст технічного розділу документа за section_id.

        Повертає текст із метаданими джерела; max_characters обмежує довжину фрагмента.
        """
        return integrations.execute("read_document_excerpt", {"section_id": section_id, "max_characters": max_characters})

    @tool
    def estimate_purchase_total(items: Items, currency: Currency,
                                include_shipping: bool = False) -> dict:
        """Оцінити вартість закупівлі за offer_id та кількостями в заданій валюті.

        Повертає суми позицій і загальну суму в мінорних одиницях із припущеннями щодо доставки.
        """
        return integrations.execute("estimate_purchase_total", {"items": items, "currency": currency, "include_shipping": include_shipping})

    @tool
    def validate_order_budget(items: Items, budget_minor: NonNegative, currency: Currency,
                               max_delivery_days: NonNegative | None = None) -> dict:
        """Перевірити, чи вкладається замовлення в бюджет із доступною кількістю й доставкою.

        Повертає загальну суму, залишок бюджету та порушені обмеження за позиціями.
        """
        return integrations.execute("validate_order_budget", {"items": items, "budget_minor": budget_minor, "currency": currency, "max_delivery_days": max_delivery_days})

    @tool
    def optimize_bundle_cost(product_ids: IDs, quantity: Positive, currency: Currency,
                              budget_minor: NonNegative | None = None,
                              max_delivery_days: NonNegative | None = None) -> dict:
        """Вибрати найдешевшу комбінацію пропозицій для заданих компонентів комплекту.

        Враховує кількість комплектів, залишки, бюджет і доставку; повертає offer_id та підсумки.
        """
        return integrations.execute("optimize_bundle_cost", {"product_ids": product_ids, "quantity": quantity, "currency": currency, "budget_minor": budget_minor, "max_delivery_days": max_delivery_days})

    return [search_product_catalog, lookup_product_by_model, resolve_product_identity,
            get_product_spec_sheet, get_product_port_details, compare_product_specs,
            search_supplier_offers, get_latest_product_prices, get_lowest_price_offer,
            rank_offers_by_delivery, get_offer_availability, verify_offer_price,
            check_device_compatibility, check_display_mode_support, check_power_delivery_support,
            find_compatible_docking_stations, find_compatible_cables, search_manufacturer_documents,
            get_product_manual, search_document_sections, read_document_excerpt,
            estimate_purchase_total, validate_order_budget, optimize_bundle_cost]
