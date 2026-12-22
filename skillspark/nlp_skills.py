from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from .config import FUZZY_MIN_LENGTH, FUZZY_THRESHOLD, RULE_CONFIDENCE
from .data_loader import load_vocab
from .schema import ExtractionResult, SkillMatch

_DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ې": "ی", "ئ": "ی", "ۓ": "ی",
    "ك": "ک",
    "ه": "ہ", "ة": "ہ", "ھ": "ہ", "ۃ": "ہ", "ۂ": "ہ",
    "ؤ": "و", "أ": "ا", "إ": "ا", "ٱ": "ا",
})
_DIACRITICS = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u200d\u200e\u200f]")
_DIGRAPHS = [("dh", "d"), ("rh", "r"), ("kh", "k"), ("gh", "g"), ("bh", "b"),
             ("jh", "j"), ("ph", "f"), ("th", "t")]


ROMAN_VARIANTS = {
    "kai": "ke", "ky": "ke", "kay": "ke", "kye": "ke",
    "kapry": "kapre", "kapray": "kapre", "kpre": "kapre", "kapde": "kapre", "kapray": "kapre",
    "hy": "hai", "hay": "hai",
    "houn": "hoon", "hon": "hoon", "hn": "hoon",
    "mai": "main", "mae": "main",
    "mjhe": "mujhe", "mujhay": "mujhe", "mujhy": "mujhe", "mujhko": "mujhe",
    "bacho": "bachon", "bachun": "bachon", "bachcho": "bachon", "bachchon": "bachon",
    "krti": "karti", "kerti": "karti", "krta": "karta", "kam": "kaam",
    "tajarba": "tajurba", "tajurbah": "tajurba", "tajrba": "tajurba",
}


def _roman_key(token: str) -> str:
    for a, b in _DIGRAPHS:
        token = token.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", token)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u200c", " ")
    text = _DIACRITICS.sub("", text)
    text = text.translate(_DIGIT_MAP).translate(_CHAR_MAP).lower()
    text = re.sub(r"n['’]t\b", " not", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    text = re.sub(r"(\d)([^\W\d_])", r"\1 \2", text)
    text = re.sub(r"([^\W\d_])(\d)", r"\1 \2", text)
    tokens = [(_roman_key(ROMAN_VARIANTS.get(t, t)) if re.fullmatch(r"[a-z]+", t) else t) for t in text.split()]
    return " ".join(tokens)


def _norm_set(words: str) -> set[str]:
    return {normalize_text(w) for w in words.split("|")}


NEG_AFTER = _norm_set("nahi|nahin|nhi|نہیں|نہی")
NEG_BEFORE = _norm_set("no|not|cannot|never|without")

LEARN_AFTER = _norm_set("seekhna|sikhna|sekhna|seekhni|sikhni|seekhne|sikhne|سیکھنا|سیکھنی|سیکھنے")
LEARN_BEFORE = _norm_set("learn|learning")

_NUMBER_WORDS = {
    "en": "one=1|two=2|three=3|four=4|five=5|six=6|seven=7|eight=8|nine=9|ten=10|eleven=11|twelve=12|"
          "fifteen=15|twenty=20|thirty=30|forty=40",
    "roman": "ek=1|aik=1|do=2|teen=3|tin=3|char=4|chaar=4|panch=5|paanch=5|chhe=6|che=6|chay=6|saat=7|sat=7|"
             "aath=8|nau=9|no=9|das=10|dus=10|gyarah=11|barah=12|baarah=12|pandrah=15|bees=20|tees=30|chalees=40",
    "ur": "ایک=1|دو=2|تین=3|چار=4|پانچ=5|چھ=6|سات=7|آٹھ=8|نو=9|دس=10|گیارہ=11|بارہ=12|پندرہ=15|بیس=20|تیس=30|چالیس=40",
}


def _number_table(langs: tuple[str, ...]) -> dict[str, float]:
    table = {}
    for lang in langs:
        for pair in _NUMBER_WORDS[lang].split("|"):
            word, value = pair.split("=")
            table.setdefault(normalize_text(word), float(value))
    return table


NUMBERS_ENGLISH = _number_table(("en", "ur", "roman"))
NUMBERS_ROMAN = _number_table(("roman", "ur", "en"))

YEAR_UNITS = _norm_set("year|years|yr|yrs|saal|sal|saalon|سال")
MONTH_UNITS = _norm_set("month|months|mahine|mahina|مہینے|مہینہ|مہینوں")
HOUR_UNITS = _norm_set("hour|hours|hr|hrs|ghante|ghanta|ghantay|گھنٹے|گھنٹہ|گھنٹوں")
DAY_WORDS = _norm_set("day|daily|roz|rozana|din|روز|روزانہ|دن")
WEEK_WORDS = _norm_set("week|weekly|hafta|haftay|hafte|ہفتہ|ہفتے")

PERSON_NOUNS = _norm_set("tailor|tailors|ladies tailor|darzi|darzan|درزی|درزن|لیڈیز ٹیلر|boutique|boutiques")
CUSTOMER_BEFORE = _norm_set("for|to")
CUSTOMER_AFTER = [normalize_text("ke liye"), normalize_text("کے لیے"), normalize_text("ko")]

SELL_WORDS = _norm_set("sell|sells|selling|sold|bechti|bechta|bechte|bechna|bech|bechti hoon|"
                       "بیچتی|بیچتا|بیچتے|بیچنا|بیچ|فروخت")
PLATFORM_WORDS = _norm_set("online|instagram|insta|facebook|fb|whatsapp|daraz|tiktok|"
                           "آن|انسٹاگرام|فیس|واٹس|دراز|ٹک")
SELL_WINDOW = 5

ROMAN_URDU_MARKERS = _norm_set(
    "main|mein|mujhe|hai|hain|hoon|hun|karti|karta|aati|aata|kaam|ka|ki|ke|aur|bhi|se|par|pe|ko|"
    "nahi|silai|kadhai|saal|ghante|bachon|apni|ghar|lekin|roz|leti|deti|banati|lagati|seeti|kapre|tajurba")


def detect_language(text: str) -> str:
    arabic = len(re.findall(r"[\u0600-\u06FF]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if arabic and latin and min(arabic, latin) > 0.25 * max(arabic, latin):
        return "mixed"
    if arabic >= latin and arabic > 0:
        return "urdu"
    tokens = set(normalize_text(text).split())
    return "roman_urdu" if len(tokens & ROMAN_URDU_MARKERS) >= 2 else "english"


def extract_numbers(tokens: list[str], language: str = "english") -> tuple[float | None, float | None]:
    words = NUMBERS_ROMAN if language in ("roman_urdu", "mixed") else NUMBERS_ENGLISH
    years = hours = None
    for i, tok in enumerate(tokens[:-1]):
        unit = tokens[i + 1]
        if re.fullmatch(r"\d+(\.\d+)?", tok):
            value = float(tok)
        elif tok in words and unit in YEAR_UNITS | MONTH_UNITS | HOUR_UNITS:
            value = words[tok]
        else:
            continue
        if unit in YEAR_UNITS:
            years = max(years or 0, value)
        elif unit in MONTH_UNITS:
            years = max(years or 0, round(value / 12, 2))
        elif unit in HOUR_UNITS:
            window = set(tokens[max(0, i - 3): i + 6])
            if window & WEEK_WORDS:
                hours = value
            elif window & DAY_WORDS:
                hours = min(value * 6, 70)
            else:
                hours = min(value * 6, 70) if value <= 12 else value
    return years, hours


class SkillExtractor:
    MAX_N = 4

    def __init__(self, vocab: dict | None = None, fuzzy: bool = True):
        self.vocab = vocab or load_vocab()
        self.fuzzy = fuzzy
        self.phrase_to_skill: dict[str, str] = {}
        self.phrases_by_len: dict[int, list[str]] = defaultdict(list)
        for skill_id, spec in self.vocab.items():
            for synonyms in spec["synonyms"].values():
                for syn in synonyms:
                    key = normalize_text(syn)
                    if key and key not in self.phrase_to_skill:
                        self.phrase_to_skill[key] = skill_id
                        self.phrases_by_len[len(key.split())].append(key)
        self.max_n = min(self.MAX_N, max(self.phrases_by_len))

    def _lookup(self, gram: str, n: int) -> tuple[str, str, float, str] | None:
        skill = self.phrase_to_skill.get(gram)
        if skill:
            return skill, gram, 1.0, "exact"
        singular = self._singular(gram)
        if singular != gram and singular in self.phrase_to_skill:
            return self.phrase_to_skill[singular], gram, 1.0, "exact"
        if not self.fuzzy or len(gram) < FUZZY_MIN_LENGTH:
            return None
        best = None
        gram_tokens = gram.split()
        for phrase in self.phrases_by_len.get(n, ()):
            if phrase[0] != gram[0] or abs(len(phrase) - len(gram)) > 3:
                continue
            if not self._tokens_close(gram_tokens, phrase.split()):
                continue
            ratio = SequenceMatcher(None, gram, phrase).ratio()
            if best is None or ratio > best[0]:
                best = (ratio, phrase)
        if best:
            return self.phrase_to_skill[best[1]], best[1], round(best[0], 2), "fuzzy"
        return None

    @staticmethod
    def _singular(gram: str) -> str:
        return " ".join(t[:-1] if re.fullmatch(r"[a-z]{3,}s", t) and not t.endswith("ss") else t
                        for t in gram.split())

    @staticmethod
    def _is_customer_context(tokens: list[str], i: int, n: int, gram: str) -> bool:
        if gram not in PERSON_NOUNS and SkillExtractor._singular(gram) not in PERSON_NOUNS:
            return False
        if i > 0 and tokens[i - 1] in CUSTOMER_BEFORE:
            return True
        after = " ".join(tokens[i + n:i + n + 2])
        return any(after.startswith(c) for c in CUSTOMER_AFTER)

    @staticmethod
    def _sells_online(tokens: list[str]) -> str | None:
        for i, tok in enumerate(tokens):
            if tok not in SELL_WORDS:
                continue
            if set(tokens[max(0, i - 2):i]) & NEG_BEFORE or set(tokens[i + 1:i + 3]) & NEG_AFTER:
                continue
            window = tokens[max(0, i - SELL_WINDOW): i + SELL_WINDOW + 1]
            platform = next((w for w in window if w in PLATFORM_WORDS), None)
            if platform:
                return f"{tok} ... {platform}"
        return None

    @staticmethod
    def _tokens_close(a_tokens: list[str], b_tokens: list[str]) -> bool:
        for a, b in zip(a_tokens, b_tokens):
            if a == b:
                continue
            if min(len(a), len(b)) < FUZZY_MIN_LENGTH or a[0] != b[0]:
                return False
            if SequenceMatcher(None, a, b).ratio() < FUZZY_THRESHOLD:
                return False
        return True

    def extract(self, text: str) -> ExtractionResult:
        norm = normalize_text(text)
        tokens = norm.split()
        used = [False] * len(tokens)
        hits: list[tuple[int, SkillMatch]] = []
        wanted_hits: list[SkillMatch] = []

        for n in range(self.max_n, 0, -1):
            for i in range(len(tokens) - n + 1):
                if any(used[i:i + n]):
                    continue
                gram = " ".join(tokens[i:i + n])
                found = self._lookup(gram, n)
                if not found:
                    continue
                skill, phrase, conf, method = found
                for j in range(i, i + n):
                    used[j] = True
                if self._is_customer_context(tokens, i, n, gram):
                    continue
                neg = bool(set(tokens[i + n:i + n + 2]) & NEG_AFTER) or bool(set(tokens[max(0, i - 3):i]) & NEG_BEFORE)
                learn = bool(set(tokens[i + n:i + n + 3]) & LEARN_AFTER) or bool(set(tokens[max(0, i - 3):i]) & LEARN_BEFORE)
                if learn:
                    wanted_hits.append(SkillMatch(skill, gram, conf, method, negated=True))
                    continue
                hits.append((i, SkillMatch(skill, gram, conf, method, negated=neg)))

        hits.sort(key=lambda h: h[0])
        positive: dict[str, SkillMatch] = {}
        negative: dict[str, SkillMatch] = {}
        for _, m in hits:
            bucket = negative if m.negated else positive
            if m.skill_id not in bucket or m.confidence > bucket[m.skill_id].confidence:
                bucket[m.skill_id] = m
        negative = {k: v for k, v in negative.items() if k not in positive}

        sold = self._sells_online(tokens)
        if sold and "online_selling" not in positive and "online_selling" not in negative and "online_selling" in self.vocab:
            positive["online_selling"] = SkillMatch("online_selling", sold, RULE_CONFIDENCE, "rule")

        wanted = {m.skill_id: m for m in wanted_hits if m.skill_id not in positive}
        matches = list(positive.values()) + self._apply_rules(positive, set(negative) | set(wanted))
        language = detect_language(text)
        years, hours = extract_numbers(tokens, language)
        return ExtractionResult(
            language=language, matches=matches, negated=list(negative.values()),
            experience_years=years, hours_per_week=hours, normalized_text=norm, wanted=list(wanted.values()))

    def _apply_rules(self, positive: dict[str, SkillMatch], blocked: set[str]) -> list[SkillMatch]:
        have, inferred, queue = set(positive), [], list(positive)
        while queue:
            src = queue.pop()
            for implied in self.vocab[src].get("implies", []):
                if implied not in have and implied not in blocked:
                    have.add(implied)
                    inferred.append(SkillMatch(implied, f"implied by {src}", RULE_CONFIDENCE, "rule"))
                    queue.append(implied)
        return inferred


def apply_resource_rules(skills: list[str], has_sewing_machine: bool) -> tuple[list[str], list[str]]:
    notes, out = [], list(skills)
    if has_sewing_machine and "basic_stitching" in out and "machine_stitching" not in out:
        out.append("machine_stitching")
        notes.append("Added 'Machine stitching' because you can stitch and own a sewing machine.")
    return out, notes
