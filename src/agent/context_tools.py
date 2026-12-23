"""Twenty working tools for unrelated office services, backed by synthetic fixtures."""
from datetime import date
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from .importer import ID, NonNegative, Positive
from .simulated_integrations import FIXTURE_VERSION, delay, page, text_matches

Text = Annotated[str, Field(min_length=1, max_length=200)]
Date = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
Limit = Annotated[int, Field(strict=True, ge=1, le=50)]


def build_context_tools(latency_ms: float) -> list:
    employees = [{"employee_id": 1, "name": "Олена Демо", "department_id": 1, "email": "olena@example.invalid"},
                 {"employee_id": 2, "name": "Андрій Демо", "department_id": 2, "email": "andrii@example.invalid"}]
    rooms = [{"room_id": 1, "name": "Дніпро", "capacity": 6, "location_id": 1},
             {"room_id": 2, "name": "Дністер", "capacity": 12, "location_id": 2}]
    events = [{"event_id": 1, "room_id": 1, "date": "2026-10-09", "start": "10:00", "end": "11:00", "title": "Командна зустріч"}]
    articles = [{"article_id": 1, "title": "Відпустки", "content": "Подати заявку на відпустку через HR-портал."},
                {"article_id": 2, "title": "Офіс", "content": "Години роботи офісу: 09:00–18:00 у робочі дні."}]

    def finish(payload):
        delay(latency_ms)
        return {**payload, "simulation": {"fixture_version": FIXTURE_VERSION,
                                          "service_requests": 1, "added_delay_ms": latency_ms,
                                          "external_action_performed": False}}

    def employee(employee_id):
        return next((e for e in employees if e["employee_id"] == employee_id), None)

    def calendar_day(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None

    @tool
    def list_departments(limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Перелічити відділи компанії, їх department_id і керівників."""
        return finish({"departments": page([{"department_id": 1, "name": "Operations", "manager_id": 1},
                                            {"department_id": 2, "name": "Marketing", "manager_id": 2}], limit, offset)})

    @tool
    def search_employee_directory(query_text: Text | None = None, department_id: ID | None = None,
                                  limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Знайти співробітників за ім'ям або відділом; повернути службові контакти."""
        return finish({"employees": page([e for e in employees if text_matches(e["name"], query_text) and
                                          (department_id is None or e["department_id"] == department_id)], limit, offset)})

    @tool
    def get_employee_profile(employee_id: ID) -> dict:
        """Отримати службовий профіль співробітника за employee_id."""
        e = employee(employee_id)
        return finish({"employee": e} if e else {"error": "employee_not_found"})

    @tool
    def get_leave_balance(employee_id: ID, year: Annotated[int, Field(ge=2020, le=2100)] = 2026) -> dict:
        """Отримати доступні дні відпустки співробітника за рік."""
        return finish({"employee_id": employee_id, "year": year, "remaining_days": 15 if year == 2026 else None}
                      if employee(employee_id) else {"error": "employee_not_found"})

    @tool
    def list_training_courses(query_text: Text | None = None, limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Знайти внутрішні навчальні курси за темою й отримати course_id."""
        courses = [{"course_id": 1, "title": "Безпека офісу"}, {"course_id": 2, "title": "Ділове спілкування"}]
        return finish({"courses": page([c for c in courses if text_matches(c["title"], query_text)], limit, offset)})

    @tool
    def get_training_enrollment(employee_id: ID, course_id: ID | None = None) -> dict:
        """Переглянути реєстрацію співробітника на курси й статус проходження."""
        return finish({"enrollments": [{"employee_id": employee_id, "course_id": 1, "status": "completed"}]
                      if course_id in (None, 1) else []} if employee(employee_id) else {"error": "employee_not_found"})

    @tool
    def list_meeting_rooms(min_capacity: Positive = 1, location_id: ID | None = None) -> dict:
        """Знайти переговорні кімнати за місткістю та офісом."""
        return finish({"rooms": [r for r in rooms if r["capacity"] >= min_capacity and
                                 (location_id is None or r["location_id"] == location_id)]})

    @tool
    def get_room_availability(room_id: ID, day: Date) -> dict:
        """Переглянути зайняті часові інтервали переговорної кімнати на дату."""
        if calendar_day(day) is None:
            return finish({"error": "invalid_calendar_date", "date": day})
        if room_id not in {r["room_id"] for r in rooms}:
            return finish({"error": "room_not_found"})
        return finish({"room_id": room_id, "date": day, "office_hours": "09:00–18:00",
                       "busy_intervals": [e for e in events if e["room_id"] == room_id and e["date"] == day]})

    @tool
    def list_calendar_events(day: Date, room_id: ID | None = None) -> dict:
        """Перелічити події внутрішнього календаря на дату, за потреби для однієї кімнати."""
        if calendar_day(day) is None:
            return finish({"error": "invalid_calendar_date", "date": day})
        return finish({"events": [e for e in events if e["date"] == day and (room_id is None or e["room_id"] == room_id)]})

    @tool
    def get_holiday_calendar(year: Annotated[int, Field(ge=2020, le=2100)] = 2026) -> dict:
        """Отримати корпоративні вихідні за рік; це внутрішній календар компанії."""
        return finish({"year": year, "holidays": [{"date": f"{year}-01-01", "name": "Corporate holiday"}],
                       "scope": "Company fixture; not an official national calendar"})

    @tool
    def search_knowledge_articles(query_text: Text, limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Знайти статті внутрішньої бази знань про офісні та кадрові процедури."""
        return finish({"articles": page([{"article_id": a["article_id"], "title": a["title"]} for a in articles
                                         if text_matches(a["title"] + " " + a["content"], query_text)], limit, offset)})

    @tool
    def read_knowledge_article(article_id: ID) -> dict:
        """Прочитати статтю внутрішньої бази знань за article_id."""
        a = next((a for a in articles if a["article_id"] == article_id), None)
        return finish({"article": a} if a else {"error": "article_not_found"})

    @tool
    def list_office_locations(city: Text | None = None) -> dict:
        """Перелічити офіси компанії, їх адреси й location_id."""
        locations = [{"location_id": 1, "city": "Київ", "address": "Демо, 1"},
                     {"location_id": 2, "city": "Львів", "address": "Демо, 2"}]
        return finish({"locations": [p for p in locations if city is None or p["city"] == city]})

    @tool
    def get_facility_schedule(location_id: ID, day: Date) -> dict:
        """Отримати години роботи офісу й планові роботи з обслуговування на дату."""
        d = calendar_day(day)
        if d is None:
            return finish({"error": "invalid_calendar_date", "date": day})
        return finish({"location_id": location_id, "date": day, "hours": "09:00–18:00" if d.weekday() < 5 else "closed", "maintenance": []}
                      if location_id in (1, 2) else {"error": "location_not_found"})

    @tool
    def list_company_vehicles(limit: Limit = 20, offset: NonNegative = 0) -> dict:
        """Перелічити службові автомобілі компанії та їх vehicle_id."""
        return finish({"vehicles": page([{"vehicle_id": 1, "name": "Demo Van", "plate": "DEMO-01"}], limit, offset)})

    @tool
    def get_vehicle_inspection(vehicle_id: ID) -> dict:
        """Отримати останній технічний огляд службового автомобіля й дату наступного."""
        return finish({"vehicle_id": vehicle_id, "last_date": "2026-09-01", "next_date": "2027-09-01", "status": "passed"}
                      if vehicle_id == 1 else {"error": "vehicle_not_found"})

    @tool
    def list_marketing_campaigns(status: Text | None = None) -> dict:
        """Перелічити маркетингові кампанії компанії за статусом."""
        campaigns = [{"campaign_id": 1, "name": "Autumn awareness", "status": "active"},
                     {"campaign_id": 2, "name": "Summer awareness", "status": "completed"}]
        return finish({"campaigns": [c for c in campaigns if status is None or c["status"] == status]})

    @tool
    def get_campaign_metrics(campaign_id: ID) -> dict:
        """Отримати покази, кліки та конверсії маркетингової кампанії."""
        return finish({"campaign_id": campaign_id, "impressions": 1000 * campaign_id,
                       "clicks": 100 * campaign_id, "conversions": 10 * campaign_id}
                      if campaign_id in (1, 2) else {"error": "campaign_not_found"})

    @tool
    def list_software_licenses(query_text: Text | None = None) -> dict:
        """Знайти корпоративні ліцензії програмного забезпечення та кількість місць."""
        licenses = [{"license_id": 1, "name": "Demo Editor", "seats": 10}, {"license_id": 2, "name": "Demo CRM", "seats": 5}]
        return finish({"licenses": [item for item in licenses if text_matches(item["name"], query_text)]})

    @tool
    def get_license_assignments(license_id: ID) -> dict:
        """Переглянути співробітників, яким призначено корпоративну ліцензію."""
        return finish({"license_id": license_id, "employee_ids": [license_id]}
                      if license_id in (1, 2) else {"error": "license_not_found"})

    return [list_departments, search_employee_directory, get_employee_profile, get_leave_balance,
            list_training_courses, get_training_enrollment, list_meeting_rooms, get_room_availability,
            list_calendar_events, get_holiday_calendar, search_knowledge_articles, read_knowledge_article,
            list_office_locations, get_facility_schedule, list_company_vehicles, get_vehicle_inspection,
            list_marketing_campaigns, get_campaign_metrics, list_software_licenses, get_license_assignments]
