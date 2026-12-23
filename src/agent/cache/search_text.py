"""GLiNER entity mapping with local value formatting for cache retrieval."""
from functools import lru_cache
from dataclasses import dataclass
import math
import re

from ..catalog_terms import category_key
from ..plan_schema import canonical, digest


LABELS = {
    "laptop model": "<laptop_model>",
    "monitor model": "<monitor_model>",
    "docking station model": "<dock_model>",
    "cable model": "<cable_model>",
    "product identifier": "<product_id>",
    "offer identifier": "<offer_id>",
}

VALUE_LABELS = {
    "budget amount": "<budget>", "item quantity": "<quantity>",
    "delivery days": "<delivery_days>", "RAM capacity": "<ram_capacity>",
    "storage capacity": "<storage_capacity>",
    "display resolution": "<resolution>", "display refresh rate": "<refresh_rate>",
    "power rating": "<power>", "screen diagonal": "<screen_size>",
    "cable length": "<cable_length>", "clock frequency": "<clock_frequency>",
}


@dataclass(frozen=True)
class NormalizedRequest:
    masked_request: str
    search_text: str
    variables: dict[str, str]
    diagnostics: dict


class SearchTextError(ValueError):
    """Normalization failed; skip this cache operation."""


@lru_cache(maxsize=2)
def load_gliner(model_name, revision, local_files_only=False):
    # Optional dependency and weights are loaded only for an actual lookup.
    try:
        import google.protobuf  # Required to decode the multilingual tokenizer's spm.model.
        from gliner import GLiNER
    except ImportError as error:
        raise SearchTextError("Відсутня залежність GLiNER / protobuf. Встановіть extra gliner: uv sync --extra gliner.") from error
    options = {"revision": revision} if revision else {}
    try:
        model = GLiNER.from_pretrained(model_name, local_files_only=True, **options)
    except OSError:
        if local_files_only:
            raise
        model = GLiNER.from_pretrained(model_name, **options)
    return model.to("cpu").eval()


def normalizer_namespace(namespace, settings):
    return digest({"namespace": namespace, "normalizer": "gliner",
        "version": 10, "model": settings.cache_gliner_model,
        "revision": settings.cache_gliner_revision,
        "threshold": settings.cache_gliner_threshold, "labels": LABELS,
        "value_labels": VALUE_LABELS, "numeric_rules": 4,
        "value_extraction": 2, "ner_gating": 3})


class GlinerNormalizer:
    def __init__(self, settings):
        self.settings = settings

    def initialize(self):
        try:
            return load_gliner(self.settings.cache_gliner_model, self.settings.cache_gliner_revision,
                               self.settings.cache_gliner_local_files_only)
        except SearchTextError:
            raise
        except Exception as error:
            raise SearchTextError(f'GLiNER initialization: {type(error).__name__}') from error

    def analyze(self, text):
        entities = self._predict_entities(text)
        masked, variables, diagnostics = self._mask(text, entities)
        diagnostics["gliner_used"] = True
        return NormalizedRequest(masked, canonical(masked), variables, diagnostics)

    def _predict_entities(self, text):
        try:
            model = self.initialize()
            labels = {**LABELS, **VALUE_LABELS}
            return model.predict_entities(text, list(labels),
                threshold=self.settings.cache_gliner_threshold)
        except SearchTextError:
            raise
        except Exception as error:
            raise SearchTextError(f"GLiNER normalization: {type(error).__name__}") from error

    def _mask(self, text, entities):
        # NER supplies semantic types, including quantities and numbers in words.
        # Unambiguous technical formats can override an incorrect NER label.
        labels = {**LABELS, **VALUE_LABELS}
        rule_spans = set(value_spans(text))
        model_spans, rejected, corrected = set(), [], []
        for entity in entities:
            start, end = entity.get("start"), entity.get("end")
            label, score = entity.get("label"), entity.get("score")
            if (type(start) is not int or type(end) is not int or
                    not 0 <= start < end <= len(text) or label not in labels or
                    isinstance(score, bool) or not isinstance(score, (int, float)) or
                    not math.isfinite(score) or score < self.settings.cache_gliner_threshold):
                continue
            value = text[start:end]
            if value != entity.get("text"):
                continue
            if label in VALUE_LABELS or label.endswith("identifier"):
                span = entity_value_span(text, start, end, label)
                if span is None:
                    rejected.append({"text": value, "label": label, "score": score,
                                     "reason": "не вдалося відокремити одне значення від одиниць або умов"})
                elif not any(span[0] < right and left < span[1]
                             for left, right, _ in rule_spans):
                    model_spans.add((*span, labels[label]))
                continue
            span = model_value_span(text, start, end)
            if span is not None:
                start, end = span
                value = text[start:end]
            explicit_type = explicit_model_type(text, start)
            marker = explicit_type or labels[label]
            eligible = span is not None and model_name(value) and not any(
                start < right and left < end for left, right, _ in rule_spans)
            if eligible:
                model_spans.add((start, end, marker))
                if marker != labels[label]:
                    corrected.append({"text": value, "label": label, "marker": marker,
                                      "reason": "тип явно зазначено перед назвою товару"})
            else:
                rejected.append({"text": value, "label": label, "score": score,
                                 "reason": "категорія, властивість або непідтверджена назва моделі"})
        # Ambiguous overlapping predictions are left unchanged, never guessed.
        accepted_models = []
        for span in sorted(model_spans):
            if any(span != other and span[0] < other[1] and other[0] < span[1]
                   for other in model_spans):
                rejected.append({"text": text[span[0]:span[1]], "marker": span[2],
                                 "reason": "неоднозначні межі або типи сутності"})
            else:
                accepted_models.append(span)
        accepted = [*rule_spans, *accepted_models]
        references, counts, replacements, variables = {}, {}, [], {}
        for start, end, marker in sorted(accepted):
            key = (marker, canonical(text[start:end]))
            if key not in references:
                counts[marker] = counts.get(marker, 0) + 1
                references[key] = marker[:-1] + f"_{counts[marker]}>"
            replacements.append((start, end, references[key]))
            variables[references[key]] = text[start:end]
        for start, end, replacement in reversed(replacements):
            text = text[:start] + replacement + text[end:]
        return text, variables, {"gliner_entities": entities, "rejected_entities": rejected,
                                 "corrected_entities": corrected,
                                 "rule_spans": len(rule_spans), "gliner_spans": len(accepted_models)}


NUMBER = r"\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?"
VALUE_PATTERN = re.compile(r"(?<![\w.,])" + NUMBER +
    r"(?:\s+(?:тисяч(?:а|і)?|тис\.?|мільйон(?:и|ів)?|thousand|million))?"
    r"(?=$|[^\w]|(?:gb|tb|гб|тб|hz|ghz|mhz|гц|ггц|мгц|w|вт|uah|usd|eur|грн|дюйм\w*|watts?|inch(?:es)?|м|m)\b)"
    r"(?![.,]\d)", re.IGNORECASE)
RESOLUTION_PATTERN = re.compile(r"(?<!\w)\d{3,5}\s*[xх×]\s*\d{3,5}(?!\w)", re.IGNORECASE)

# These describe formatting, not which nouns imply quantity or delivery.
UNIT_PATTERN = re.compile(
    r"(?:uah|usd|eur|грн|грив\w*|долар\w*|євро|gb|tb|гб|тб|"
    r"hz|ghz|mhz|гц|ггц|мгц|w|watts?|вт|ват\w*|дюйм\w*|inch(?:es)?|"
    r"м|m|метр\w*|дні|днів|день|дня|days?|шт\.?|штук\w*|одиниц\w*|units?|items?)\b|[\"″]",
    re.IGNORECASE)
VALUE_PREFIX = re.compile(
    r"\s*(?:(?:не\s+(?:менше|більше)|щонайменше|щонайбільше|від|до|за|"
    r"протягом|упродовж|впродовж|at\s+(?:least|most)|up\s+to|within|of|from|over|under)|[<>=≤≥])\s*",
    re.IGNORECASE)
SCOPE_WORD = re.compile(
    r"\b(?:не|без|лише|тільки|або|чи|від|до|за|на|для|not|without|only|or|per|for)\b",
    re.IGNORECASE)
WORD_VALUE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*(?:\s+[^\W\d_]+(?:['’\-][^\W\d_]+)*)*")


def entity_value_span(text, start, end, label):
    """Use the NER type; trim units/comparisons without classifying word numbers."""
    value = text[start:end]
    resolutions = list(RESOLUTION_PATTERN.finditer(value))
    if resolutions:
        if label != "display resolution" or len(resolutions) != 1:
            return None
        match = resolutions[0]
        return start + match.start(), start + match.end()
    numbers = list(VALUE_PATTERN.finditer(value))
    if numbers:
        if len(numbers) != 1:
            return None
        match = numbers[0]
        return start + match.start(), start + match.end()
    if any(character.isdigit() for character in value) or label.endswith("identifier"):
        return None
    # A word value is supplied by NER, not checked against a numeral dictionary.
    left, right = start, end
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    prefix = VALUE_PREFIX.match(text[left:right])
    if prefix:
        left += prefix.end()
    units = [match for match in UNIT_PATTERN.finditer(text[left:right])
             if match.start() == 0 or not text[left + match.start() - 1].isalnum()]
    if units:
        if len(units) != 1 or text[left + units[0].end():right].strip():
            return None
        right = left + units[0].start()
        while right > left and text[right - 1].isspace():
            right -= 1
    value = text[left:right]
    # A property name (RAM) or intent word (ціни) is not a numeric value.
    follows_unit = UNIT_PATTERN.match(text[right:].lstrip())
    if (units or follows_unit) and WORD_VALUE.fullmatch(value) and not SCOPE_WORD.search(value):
        return left, right
    return None


def value_spans(text):
    """Identify typed values while preserving units, comparisons and scope verbatim."""
    resolutions = [match.span() for match in RESOLUTION_PATTERN.finditer(text)]
    for start, end in resolutions:
        yield start, end, "<resolution>"
    for match in VALUE_PATTERN.finditer(text):
        start, end = match.span()
        if any(start < right and left < end for left, right in resolutions):
            continue
        before = canonical(text[max(0, start - 65):start])
        after = canonical(text[end:end + 55])
        marker = None
        for identifier in ("product", "offer"):
            if match[0].isascii() and match[0].isdigit() and re.search(
                    rf"\b{identifier}_id\s*[:=]\s*$", before):
                marker = f"<{identifier}_id>"
        if marker is None and (re.match(r"(?:uah|usd|eur|грн|грив\w*|долар\w*|євро)\b", after) or
                re.search(r"(?:бюджет|budget)(?:\s+(?:до|від|of|up to))?\s*[:=]?\s*$", before)):
            marker = "<budget>"
        units = re.match(r"(?:gb|tb|гб|тб)\b\s*(.*)", after)
        if marker is None and units:
            tail = units[1]
            if re.search(r"(?:ram|озп|оператив\w*(?:\s+пам['’]?ят\w*)?)(?:\s+(?:від|до|не менше|не більше|of|at least|at most))?\s*[:=]?\s*$", before) or re.match(r"(?:ram\b|озп\b|оператив|пам['’]?ят)", tail):
                marker = "<ram_capacity>"
            elif re.search(r"(?:ssd|storage|накопич\w*)(?:\s+(?:на|від|до|не менше|не більше|of|at least|at most))?\s*[:=]?\s*$", before) or re.match(r"(?:ssd\b|storage\b|накопич)", tail):
                marker = "<storage_capacity>"
        if marker is None:
            for unit, kind in (
                    (r"(?:hz|гц)\b", "refresh_rate"),
                    (r"(?:ghz|mhz|ггц|мгц)\b", "clock_frequency"),
                    (r"(?:w|watts?|вт|ват\w*)\b", "power"),
                    (r'(?:дюйм\w*|inches|inch)\b|[\"″]', "screen_size"),
                    (r"(?:m|метр\w*|м)\b", "cable_length")):
                if re.match(unit, after):
                    marker = f"<{kind}>"
                    break
        if marker:
            yield start, end, marker


MODEL_VALUE = re.compile(r"[A-Za-z][A-Za-z0-9.+/\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9.+/\-]*)*")
MODEL_PREFIX = re.compile(
    r"\b(?P<kind>ноутбук\w*|ноут\w*|laptops?|монітор\w*|monitors?|"
    r"док[- ]станці\w*|docking station|docks?|кабел\w*|кабель|cables?)\s*[«\"'“]?\s*$",
    re.IGNORECASE)


def model_value_span(text, start, end):
    """Keep the model itself; preserve surrounding Ukrainian category words."""
    match = MODEL_VALUE.search(text[start:end])
    return (start + match.start(), start + match.end()) if match else None


def explicit_model_type(text, start):
    match = MODEL_PREFIX.search(text[max(0, start - 65):start])
    if not match:
        return None
    kind = match['kind'].casefold()
    if kind.startswith(('ноут', 'laptop')):
        return '<laptop_model>'
    if kind.startswith(('монітор', 'monitor')):
        return '<monitor_model>'
    if kind.startswith(('док', 'dock')):
        return '<dock_model>'
    return '<cable_model>'


def model_name(value):
    """Keep categories, interface names and measurements out of model placeholders."""
    normalized = canonical(value)
    if category_key(value) is not None or normalized in ("ram", "ssd", "usb", "usb-c", "hdmi", "displayport"):
        return False
    if re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:gb|tb|гб|тб|w|вт|hz|гц)?|\d+\s*[xх×]\s*\d+", normalized):
        return False
    # Current catalog model names use Latin identifiers; native category inflections
    # (ноутбука, док-станцію, потрібні кабелі) are never treated as product names.
    return MODEL_VALUE.fullmatch(value) is not None and (any(character.isdigit() for character in value) or
            any(character.isupper() for character in value))
