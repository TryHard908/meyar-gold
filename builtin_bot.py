"""
The built-in assistant: free, no API key, no internet.

It recognises the common gold questions in Arabic (price, value of a weight with making
charges, what a budget buys, forecasts, accuracy, zakat, karats, why the price moved, buy or
sell, sources) and answers from the app's live Snapshot with exact arithmetic. Anything it
doesn't recognise gets a short list of questions it can answer.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

import forecast as fc
from assistant import GOLD_NISAB_G, SILVER_NISAB_G, ZAKAT_RATE, Snapshot, ar_date

# ---------------------------------------------------------------- text normalisation
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")
_MARKS = re.compile(r"[ً-ٰٟـ]")          # tashkeel + tatweel
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي",
                          "ؤ": "و", "ئ": "ي"})


def normalize(text: str) -> str:
    t = text.translate(_DIGITS).replace("٬", "")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)          # 1,000 -> 1000
    t = _MARKS.sub("", t).translate(_LETTERS).lower()
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)               # keep decimal points only
    t = re.sub(r"[؟?!,،؛:;()\[\]\"'«»/\\\-_*]", " ", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "


_PREFIX = r"(?:و|ف|ب|ل|ك)?(?:ال|لل)?"   # و، ف، ب، ل، ك + ال: «الفرق»، «بالذهب»، «وليش»


def _has(q: str, words) -> bool:
    """Short words (3 letters or less) must be whole words, optionally with a common prefix;
    longer ones may be part of a word. Symbols such as '$' match anywhere."""
    for w in words:
        if len(w) <= 3 and w.isalpha():
            if re.search(rf"(?<!\w){_PREFIX}{re.escape(w)}(?!\w)", q):
                return True
        elif w in q:
            return True
    return False


# ---------------------------------------------------------------- what the question mentions
_CURRENCY_WORDS = [  # order matters: the specific dinar/riyal before the generic word
    ("KWD", ("كويتي", "دينار كويت", "kwd")), ("JOD", ("اردني", "دينار", "دنانير", "jod")),
    ("QAR", ("قطري", "qar")), ("SAR", ("سعودي", "ريال", "sar")),
    ("AED", ("اماراتي", "درهم", "دراهم", "aed")), ("EGP", ("مصري", "جنيه", "egp")),
    ("TRY", ("تركي", "try")), ("EUR", ("يورو", "eur")),
    ("USD", ("دولار", "$", "usd")),
]
_WEIGHT = re.compile(r"(\d+(?:\.\d+)?)\s*(كيلو|كغ|kg|غرامات|غرام|غم|غ|جرامات|جرام|جم|grams|gram|g|"
                     r"اونصات|اونصه|اونص|oz)(?!\w)")
_MAKING = re.compile(r"(?:صياغه|مصنعيه|اجره|اجور)\D{0,25}?(\d+(?:\.\d+)?)")
_MONEY = re.compile(r"(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?\s*(دينار|دنانير|ريال|ريالات|درهم|دراهم|جنيه|"
                    r"جنيهات|ليره|ليرات|يورو|دولار|دولارات|\$|usd|jod|sar|aed|egp|kwd|qar|eur)")


# currencies the app has no exchange rate for (checked first: "دينار عراقي" is not the Jordanian dinar)
_UNSUPPORTED = {"سوري": "الليرة السورية", "لبناني": "الليرة اللبنانية", "عراقي": "الدينار العراقي",
                "عماني": "الريال العماني", "بحريني": "الدينار البحريني", "يمني": "الريال اليمني",
                "ليبي": "الدينار الليبي", "تونسي": "الدينار التونسي", "جزائري": "الدينار الجزائري",
                "مغربي": "الدرهم المغربي", "سوداني": "الجنيه السوداني"}


def unsupported_currency(q: str) -> str | None:
    for word, name in _UNSUPPORTED.items():
        if word in q and _has(q, ["ليره", "ليرات", "دينار", "ريال", "درهم", "جنيه", "عمله", "بال"]):
            return name
    return None


def find_currency(q: str) -> str | None:
    if unsupported_currency(q):
        return None
    for code, words in _CURRENCY_WORDS:
        if _has(q, words):
            return code
    return None


def find_karat(q: str) -> int | None:
    m = (re.search(r"عيار\s*(\d{1,2})(?!\d)", q) or re.search(r"(?<!\d)(\d{1,2})\s*(?:قيراط|k)(?!\w)", q)
         or re.search(r"(?<!\w)ال(24|22|21|18)(?!\d)", q))
    return int(m.group(1)) if m else None


def find_weight(q: str) -> float | None:
    """Grams mentioned in the question (ounces and kilos converted); skips 'عيار 21 غرام'."""
    for m in _WEIGHT.finditer(q):
        if q[max(0, m.start() - 6):m.start()].rstrip().endswith("عيار"):
            continue
        n, unit = float(m.group(1)), m.group(2)
        if unit in ("كيلو", "كغ", "kg"):
            n *= 1000
        elif unit.startswith("اونص") or unit == "oz":
            n *= fc.GRAMS_PER_OZ
        return n
    return 2.0 if _has(q, ["غرامين", "جرامين"]) else None


def find_making(q: str) -> float:
    if _has(q, ["بدون صياغه", "بلا صياغه", "بدون مصنعيه"]):
        return 0.0
    m = _MAKING.search(q)
    return float(m.group(1)) if m else 0.0


_NUMBER = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(الف|الاف|مليون)?(?![\d.])")


def find_budget(q: str) -> float | None:
    """An amount of money: a number with a currency word, or a bare number in a budget question."""
    making = _MAKING.search(q)

    def is_other(m) -> bool:   # the making charge, a karat or a weight, not money
        if making and making.start() <= m.start() <= making.end():
            return True
        before = q[max(0, m.start() - 6):m.start()]
        return before.rstrip().endswith("عيار") or before.endswith("ال") or bool(_WEIGHT.match(q, m.start()))

    def value(m) -> float:
        return float(m.group(1)) * {"الف": 1e3, "الاف": 1e3, "مليون": 1e6}.get(m.group(2) or "", 1)

    for m in _MONEY.finditer(q):
        if not is_other(m):
            return value(m)
    if _has(q, BUDGET):
        for m in _NUMBER.finditer(q):
            if not is_other(m):
                return value(m)
    return None


def find_horizon(q: str) -> str:
    if re.search(r"(?:3|ثلاث|ثلاثه|تلات|تلاته)\s*(?:اشهر|شهور)", q):
        return "3 أشهر"
    if _has(q, ["اسبوع", "جمعه", "ايام", "بكره", "بكرا", "غدا"]):
        return "أسبوع"
    return "شهر"


# ---------------------------------------------------------------- intents (checked in this order)
THANKS = ["شكرا", "تسلم", "يعطيك العافيه", "مشكور", "ممنون", "thanks"]
ZAKAT = ["زكاه", "زكات", "نصاب"]
ACCURACY = ["دقه", "دقيق", "بتصيب", "تصيب", "صدقت", "موثوق", "نسبه الخطا", "بتغلط", "يغلط",
            "مصداقيه", "اعتمد عليه", "اعتماد عليه", "سجل التوقع"]
ADVICE = ["اشتري ولا", "ابيع ولا", "بيع ولا", "استثمر", "استثمار", "وقت مناسب", "الوقت المناسب",
          "انصحني", "تنصح", "بتنصح", "نصيحه", "فرصه", "منيح اشتري", "احسن اشتري", "لازم اشتري",
          "لازم ابيع", "اشتري هلا", "ابيع هلا", "اشتري الان", "ابيع الان", "ادخر", "ادخار", "اخبي"]
FORECAST = ["توقع", "رح يصير", "حيصير", "بعد شهر", "بعد اسبوع", "بعد 3", "بعد ثلاث", "الشهر الجاي",
            "الشهر القادم", "الاسبوع الجاي", "الاسبوع القادم", "مستقبل", "رح يطلع", "رح ينزل",
            "حيطلع", "حينزل", "بيطلع", "بينزل", "سيرتفع", "سينخفض", "رح يرتفع", "رح ينخفض", "بكره",
            "بكرا", "غدا", "الايام الجايه", "الفتره الجايه", "الفتره القادمه"]
_BUY_SELL = re.compile(r"(?<!\w)(?:اشتري|ابيع|نشتري|نبيع|بشتري|ببيع|شراء|بيع)(?!\w)")
_WHEN = ["ولا", "او", "استنى", "استني", "انتظر", "مناسب", "منيح", "احسن", "لازم", "هلا", "هلق", "الان",
         "هالوقت", "هالفتره"]


def is_advice(q: str) -> bool:
    """«should I buy or sell (now)?» in its many phrasings."""
    return _has(q, ADVICE) or (bool(_BUY_SELL.search(q)) and _has(q, _WHEN))


BUDGET = ["معي", "عندي مبلغ", "ميزانيه", "ميزانيتي", "بمبلغ", "كم غرام", "قديش غرام", "بقدر اشتري",
          "بشتري", "يجيب", "بيجيب", "بيجيبلي", "يكفي", "بيكفي", "بيطلعلي"]
WHY = ["ليش", "لماذا", "ليه", "لشو", "سبب", "اسباب", "عوامل", "يتحرك", "بيتحرك", "نازل", "طالع",
       "ارتفع", "انخفض", "هبط", "صعد", "مؤشر الدولار", "قوه الدولار", "الفائده", "النفط", "الفضه",
       "حرب", "اخبار", "تغير"]
COLOR = ["لون", "الوان", "ابيض", "وردي", "روز", "rose", "white gold"]
AUTHENTIC = ["حقيقي", "مغشوش", "اصلي", "تقليد", "مزيف", "فالصو", "مغناطيس", "دمغه", "ختم", "كيف اعرف",
             "كيف بعرف", "كيف افحص", "فحص الذهب"]
KARATS_Q = ["فرق", "شو يعني عيار", "معني عيار", "يعني عيار", "نقاوه", "نسبه الذهب", "انقي",
            "افضل عيار", "احسن عيار", "اي عيار", "عيارات"]
SOURCES = ["مصدر", "مصادر", "من وين", "كيف بتحسب", "كيف تحسب", "كيف بتتوقع", "كيف تتوقع", "طريقه",
           "منهجيه", "نموذج", "موديل", "خوارزميه", "arima"]
PRICE = ["سعر", "كم", "بكم", "قديش", "اديش", "ثمن", "يسوي", "بيسوي", "تسوي", "بتسوي", "حق", "اليوم",
         "حاليا", "الان", "هلا", "غرام", "اونصه", "ذهب", "دهب"]
GREET = ["مرحبا", "مرحبتين", "اهلا", "السلام", "هاي", "هلا", "صباح", "مساء", "مين انت", "شو انت",
         "شو بتعمل", "شو بتقدر", "ساعدني", "كيف بتساعد", "hello", "hi"]


# ---------------------------------------------------------------- answers
def _m(x: float) -> str:
    return f"{x:,.2f}"


def _mul(a: float, b: float) -> float:
    """a × b rounded to 2 decimals the way money is rounded (half up), on the exact decimal
    values shown, so a shown sum always adds up (7,371.00 × 2.5% = 184.28, not 184.27)."""
    return float((Decimal(str(a)) * Decimal(str(b))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:+.2f}%"


def _n(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if x % 1 else f"{x:,.0f}"


class _Ctx:
    """The question plus the snapshot, with prices for any karat from 8 to 24."""

    def __init__(self, s: Snapshot, cur: str, karat: int, unit: str):
        self.s, self.cur, self.karat, self.unit = s, cur, karat, unit
        self.name = s.currencies[cur][0]

    def price(self, karat: int | None = None, usd_oz: float | None = None, unit: str | None = None) -> float:
        usd_oz = self.s.oz_now if usd_oz is None else usd_oz
        per = 1.0 if (unit or self.unit) == "أونصة" else 1 / fc.GRAMS_PER_OZ
        return usd_oz * per * (karat or self.karat) / 24 * self.s.fx[self.cur]

    def source(self) -> str:
        basis = "السعر الفوري المقدّر" if self.s.spot_used else "سعر عقود COMEX الآجلة"
        return f"آخر إغلاق: {ar_date(self.s.last_date)} · {basis}"


def _examples(c: _Ctx) -> list[str]:
    return [f"- كم سعر غرام عيار {c.karat} اليوم؟", f"- كم ثمن 20 غرام عيار {c.karat} إذا الصياغة 3 للغرام؟",
            "- كم غرام بشتري بـ 500؟", "- شو التوقع بعد شهر؟", "- قديش التوقعات دقيقة؟",
            "- كيف أحسب زكاة 100 غرام عيار 21؟", "- ليش الذهب تغيّر هالشهر؟", "- شو الفرق بين عيار 21 و 18؟"]


def ans_price(c: _Ctx) -> str:
    p = c.price()
    others = " · ".join(f"عيار {k}: **{_m(c.price(int(k)))}**" for k in fc.KARATS if int(k) != c.karat)
    lines = [f"سعر {c.unit} الذهب عيار {c.karat} اليوم: **{_m(p)} {c.name}**.", "", f"- {others}"]
    if "أسبوع" in c.s.changes:
        lines.append(f"- التغيّر خلال أسبوع: **{_pct(c.s.changes['أسبوع'])}**")
    if c.unit == "أونصة":
        lines.append(f"- الأونصة = {fc.GRAMS_PER_OZ:.2f} غرام")
    lines += ["", f"_{c.source()}. هذا سعر الذهب الخام؛ المحلات تضيف أجرة الصياغة._"]
    return "\n".join(lines)


def ans_value(c: _Ctx, grams: float, making: float) -> str:
    p = round(c.price(unit="غرام"), 2)   # the shown price, so the shown sum adds up
    metal = _mul(grams, p)
    lines = [f"قيمة **{_n(grams)} غرام** عيار {c.karat} اليوم: **{_m(metal)} {c.name}** (قيمة الذهب الخام).", "",
             f"- الحساب: {_n(grams)} × {_m(p)} = {_m(metal)}"]
    if making:
        mk = _mul(grams, making)
        lines += [f"- أجرة الصياغة: {_n(grams)} × {_n(making)} = {_m(mk)}",
                  f"- **سعر الشراء من المحل تقريباً: {_m(round(metal + mk, 2))} {c.name}**"]
    else:
        lines.append("- إذا رح تشتريها من محل، أضف أجرة الصياغة لكل غرام (اسأل المحل عنها).")
    lines += ["", "_عند البيع يدفع المحل عادةً قيمة الذهب الخام فقط (وقد يخصم نسبة بسيطة)، "
                  "ولا تُسترد أجرة الصياغة._", f"_{c.source()}._"]
    return "\n".join(lines)


def ans_budget(c: _Ctx, amount: float, making: float) -> str:
    p = round(c.price(unit="غرام"), 2)
    per_g = p + making
    lines = [f"بمبلغ **{_m(amount)} {c.name}** بتشتري تقريباً **{amount / per_g:,.2f} غرام** عيار {c.karat}.", "",
             f"- سعر الغرام الخام: {_m(p)}"]
    if making:
        lines.append(f"- مع أجرة صياغة {_n(making)} للغرام تصير التكلفة {_m(per_g)} للغرام")
    else:
        lines.append("- هذا بدون أجرة الصياغة؛ إذا المحل بياخد صياغة رح تكون الكمية أقل.")
    lines += ["", f"_{c.source()}._"]
    return "\n".join(lines)


def ans_forecast(c: _Ctx, horizon: str, grams: float | None) -> str:
    f, a = c.s.forecasts[horizon], c.s.accuracy.get(horizon)
    lo, hi, mid = (c.price(usd_oz=f[k]) for k in ("lo80", "hi80", "central"))
    lo95, hi95 = c.price(usd_oz=f["lo95"]), c.price(usd_oz=f["hi95"])
    lines = [f"بعد {horizon} ({ar_date(f['target'])})، نتوقع سعر {c.unit} عيار {c.karat} يكون بين "
             f"**{_m(lo)} و {_m(hi)} {c.name}** (احتمال 80%).", "",
             f"- القيمة الوسطى: {_m(mid)} (اليوم {_m(c.price())})",
             f"- نطاق أوسع باحتمال 95%: {_m(lo95)} – {_m(hi95)}"]
    if grams:
        g_lo, g_hi = c.price(usd_oz=f["lo80"], unit="غرام"), c.price(usd_oz=f["hi80"], unit="غرام")
        lines.append(f"- قيمة {_n(grams)} غرام وقتها: بين {_m(grams * g_lo)} و {_m(grams * g_hi)}")
    if a:
        tail = ("، والقيمة الوسطى ما كانت أدق من افتراض بقاء السعر كما هو" if a["mape"] >= a["mape_rw"]
                else "")
        lines.append(f"- بالاختبار على {a['n']} حالة سابقة، وقع السعر داخل نطاق الـ80% في "
                     f"{a['cov80']:.0f}% من المرات{tail}.")
    lines += ["", "_توقع إحصائي من حركة السعر فقط، وما بيعرف الأخبار. مش نصيحة استثمارية._"]
    return "\n".join(lines)


def ans_accuracy(c: _Ctx) -> str:
    lines = ["هيك كانت دقة التوقعات لما جربناها على الماضي (بدون ما يشوف النموذج المستقبل):", ""]
    for h, a in c.s.accuracy.items():
        lines.append(f"- **{h}**: السعر وقع داخل نطاق الـ80% في **{a['cov80']:.0f}%** من {a['n']} حالة، "
                     f"ومتوسط خطأ القيمة الوسطى {a['mape']:.1f}% (مقابل {a['mape_rw']:.1f}% لو افترضنا إن "
                     "السعر ما بيتغير).")
    done = {h: t for h, t in c.s.track.items() if t.get("n")}
    for h, t in done.items():
        lines.append(f"- سجل حقيقي ({h}): {t['n']} توقع وصل تاريخه، {t['cov80']:.0f}% منها داخل النطاق.")
    lines += ["", "يعني: **النطاق** مفيد، بس الرقم الوسطي مش أدق من سعر اليوم، وكل ما طالت المدة قلّت الدقة."]
    return "\n".join(lines)


def ans_zakat(c: _Ctx, grams: float | None) -> str:
    g24 = round(c.price(24, unit="غرام"), 2)
    unit_price = round(c.price(unit="غرام"), 2)
    purity = c.karat / 24
    nisab_eq = f"{GOLD_NISAB_G / purity:,.2f} غرام عيار {c.karat}"
    if grams:
        pure, value = grams * purity, _mul(grams, unit_price)
        if pure >= GOLD_NISAB_G:
            lines = [f"{_n(grams)} غرام عيار {c.karat} = {pure:,.2f} غرام ذهب صافي، وهذا **فوق النصاب** "
                     f"({GOLD_NISAB_G} غرام صافي).", "",
                     f"- قيمتها اليوم: {_n(grams)} × {_m(unit_price)} = {_m(value)} {c.name}",
                     f"- الزكاة (2.5%): {_m(value)} × 2.5% = **{_m(_mul(value, ZAKAT_RATE))} {c.name}**",
                     "- بتجب إذا مرّت عليها سنة هجرية كاملة وهي فوق النصاب."]
        else:
            lines = [f"{_n(grams)} غرام عيار {c.karat} = {pure:,.2f} غرام ذهب صافي، وهذا **أقل من النصاب** "
                     f"({GOLD_NISAB_G} غرام صافي = {nisab_eq})، فما عليها زكاة حسب نصاب الذهب."]
    else:
        ex = _mul(100, unit_price)
        lines = ["زكاة الذهب باختصار:", "",
                 f"- **النصاب:** {GOLD_NISAB_G} غرام ذهب صافي = {nisab_eq}، وقيمته اليوم "
                 f"**{_m(GOLD_NISAB_G * g24)} {c.name}**.",
                 "- إذا ملكت ذهباً بقدر النصاب أو أكثر ومرّت عليه سنة هجرية، تُخرج **2.5%** من قيمته.",
                 f"- مثال: 100 غرام عيار {c.karat} قيمتها {_m(ex)} ← الزكاة **{_m(_mul(ex, ZAKAT_RATE))} {c.name}**"
                 + ("." if 100 * purity >= GOLD_NISAB_G else " (لو بلغت النصاب)."),]
    if c.s.silver_usd_oz:
        silver = SILVER_NISAB_G * c.s.silver_usd_oz / fc.GRAMS_PER_OZ * c.s.fx[c.cur]
        lines.append(f"- بعض العلماء يعتمدون نصاب الفضة ({SILVER_NISAB_G} غرام فضة ≈ {_m(silver)} {c.name}).")
    lines += ["", "_في اختلاف بين العلماء ببعض التفاصيل (مثل الذهب الملبوس للزينة)، فتأكد من عالم ثقة "
                  "أو دائرة الإفتاء ببلدك._"]
    return "\n".join(lines)


COINS = {"انجليزي": ("الليرة الإنجليزية", 7.98805, 22), "انكليزي": ("الليرة الإنجليزية", 7.98805, 22),
         "رشادي": ("الليرة الرشادية", 7.216, 22)}


def ans_coins(c: _Ctx) -> str:
    lines = ["قيمة الذهب الخام بالليرات الذهبية الشائعة اليوم:", ""]
    for name, grams, karat in {v[0]: v for v in COINS.values()}.values():
        lines.append(f"- **{name}**: {grams:g} غرام عيار {karat} = {grams * karat / 24:,.2f} غرام صافي، "
                     f"قيمتها الخام **{_m(grams * c.price(karat, unit='غرام'))} {c.name}**")
    lines += ["", "_المحلات عادةً تبيع الليرات بفرق بسيط فوق قيمتها الخام. "
                  f"{c.source()}._"]
    return "\n".join(lines)


def ans_color(c: _Ctx) -> str:
    return "\n".join([
        "الذهب الصافي (عيار 24) لونه **أصفر لامع ودافئ**، وكل ما زاد العيار صار الأصفر أغمق وأغنى.", "",
        "- **الذهب الأبيض:** ذهب مخلوط بمعادن بيضاء (مثل البلاديوم أو الفضة)، وغالباً مطلي بالروديوم عشان يلمع.",
        "- **الذهب الوردي (روز):** ذهب مخلوط بنسبة أعلى من النحاس.",
        f"- اللون ما بيحدد القيمة؛ القيمة بالعيار والوزن. سعر غرام عيار {c.karat} اليوم "
        f"**{_m(c.price(unit='غرام'))} {c.name}**."])


def ans_authentic(c: _Ctx) -> str:
    return "\n".join([
        "كيف تتأكد إن الذهب حقيقي:", "",
        "- **الدمغة (الختم):** رقم على القطعة بيدل على العيار: 999 = عيار 24، 916 = عيار 22، "
        "875 = عيار 21، 750 = عيار 18.",
        "- **الفاتورة:** اشترِ من محل موثوق، وخذ فاتورة فيها الوزن والعيار وأجرة الصياغة.",
        "- **المغناطيس:** الذهب ما بينجذب للمغناطيس؛ إذا انجذبت القطعة فهي مش ذهب، بس عدم الانجذاب "
        "لحاله ما بيثبت إنها ذهب.",
        "- **الأدق:** الفحص عند صائغ أو مختبر معتمد (جهاز XRF) بدون ما تنخدش القطعة.", "",
        "_إذا عندك شك، اسأل جهة الدمغة الرسمية ببلدك._"])


_KARAT_NOTES = {
    "24": "ذهب صافي تقريباً (99.9%)، طري، ويُستخدم للسبائك والليرات الاستثمارية",
    "22": "91.7% ذهب، منتشر بالخليج والهند للمصاغ",
    "21": "87.5% ذهب، الأكثر انتشاراً بمصاغ بلاد الشام والخليج ومصر",
    "18": "75% ذهب، أقسى وأرخص، مناسب للقطع الناعمة والمرصّعة بالأحجار",
}


def ans_karats(c: _Ctx) -> str:
    lines = ["العيار يعني نسبة الذهب الصافي بالقطعة (من 24 جزء):", ""]
    for k in fc.KARATS:
        lines.append(f"- **عيار {k}**: {_KARAT_NOTES[k]}. سعر الغرام اليوم **{_m(c.price(int(k), unit='غرام'))} "
                     f"{c.name}**.")
    lines += ["", "كل ما زاد العيار زاد سعر الغرام، بس القطعة بتكون أطرى. للادخار، العيار الأعلى مع صياغة "
                  "قليلة بيكون أوفر عادةً عند إعادة البيع."]
    return "\n".join(lines)


def ans_why(c: _Ctx) -> str:
    ch = c.s.changes
    lines = [f"الذهب تغيّر **{_pct(ch.get('أسبوع'))}** خلال أسبوع و **{_pct(ch.get('شهر'))}** خلال شهر "
             "(بالدولار).", ""]
    if c.s.factors:
        lines.append("أهم العوامل اللي بتأثر عليه، وحركتها آخر شهر:")
        for x in c.s.factors:
            arrow = "▲" if x["change_1m"] > 0 else "▼"
            rel = ("عكسية" if x["corr"] < -0.2 else "طردية" if x["corr"] > 0.2 else "ضعيفة حالياً")
            lines.append(f"- **{x['name']}** {arrow} {abs(x['change_1m']):.1f}%: {x['why']}. "
                         f"علاقته بالذهب آخر سنة {rel}.")
    else:
        lines.append("بيانات عوامل السوق مش متاحة هلأ.")
    lines += ["", "_الأخبار (قرارات الفائدة، الحروب، مشتريات البنوك المركزية) كمان بتحرّك السعر، وهاي ما "
                  "بتظهر بالأرقام هون._"]
    return "\n".join(lines)


def ans_advice(c: _Ctx) -> str:
    f = c.s.forecasts.get("شهر")
    lines = ["ما بقدر أقلك تشتري أو تبيع؛ القرار بيعتمد على وضعك وأهدافك، وما حدا بيعرف السعر الجاي "
             "بالضبط. بس هاي أرقام بتساعدك:", "",
             f"- سعر غرام عيار {c.karat} اليوم {_m(c.price(unit='غرام'))} {c.name}، وأقل من أعلى سعر بسنة "
             f"بـ {(1 - c.s.oz_now / c.s.hi52) * 100:.1f}%.",
             f"- تغيّر {_pct(c.s.changes.get('أسبوع'))} خلال أسبوع، و{_pct(c.s.changes.get('شهر'))} خلال شهر."]
    if f:
        lines.append(f"- توقع الشهر: بين {_m(c.price(usd_oz=f['lo80'], unit='غرام'))} و "
                     f"{_m(c.price(usd_oz=f['hi80'], unit='غرام'))} باحتمال 80%، يعني الطلوع والنزول واردين.")
    lines += ["- المصاغ بتخسر أجرة صياغته عند البيع، فللادخار السبائك والليرات بصياغة قليلة أوفر.",
              "- اشترِ من محل موثوق، وخذ فاتورة فيها الوزن والعيار وأجرة الصياغة.", "",
              "_هذه معلومات وليست نصيحة استثمارية._"]
    return "\n".join(lines)


def ans_sources(c: _Ctx) -> str:
    return "\n".join([
        "من وين بتجي الأرقام وكيف بنحسب التوقع:", "",
        "- **سعر الذهب:** عقود الذهب الآجلة في بورصة COMEX (الرمز GC=F) من Yahoo Finance، والسعر الفوري "
        "اللحظي من gold-api.com. السعر المرجعي العالمي هو LBMA Gold Price.",
        "- **العملات:** أسعار الربط الرسمية للدينار الأردني والريال السعودي والقطري والدرهم، وباقي العملات "
        "من Yahoo Finance.",
        "- **التوقع:** متوسط ثلاث نماذج إحصائية (ARIMA، التمهيد الأسي، والمشي العشوائي) على آخر ~3 سنوات، "
        "والنطاق من تقلب السوق الحالي (طريقة RiskMetrics).",
        "- **الدقة:** جربنا النموذج على الماضي بدون ما يشوف المستقبل؛ التفاصيل بتبويب «التحليل» ← «دقة التوقع».",
        "", f"_{c.source()}. التفاصيل الكاملة بتبويب «عن البيانات»._"])


def ans_greet(c: _Ctx) -> str:
    return "\n".join(["أهلاً! أنا معيار 🪙، بجاوبك عن الذهب من أرقام اليوم. جرّب تسألني:", "",
                      *_examples(c)])


def ans_unknown(c: _Ctx) -> str:
    return "\n".join(["ما قدرت أفهم سؤالك بالضبط 🙏. بفهم أسئلة الذهب الشائعة، مثل:", "", *_examples(c)])


def answer(s: Snapshot, question: str) -> str:
    q = normalize(question)
    cur = find_currency(q) or s.view_cur
    if cur not in s.fx:
        cur = s.view_cur
    karat = find_karat(q)
    weight = find_weight(q)
    if weight is not None:
        weight = round(weight, 2)   # the weight as shown, so every shown sum adds up
    unit ="أونصة" if (_has(q, ["اونصه", "اونصات", "oz"]) and weight is None) else "غرام"
    if karat is None:
        karat = 24 if unit == "أونصة" else int(s.view_karat)
    c = _Ctx(s, cur, karat, unit)
    if not 8 <= karat <= 24:
        return "العيار لازم يكون بين 8 و 24 (الأشهر: 24 و 22 و 21 و 18). جرّب تكتب مثلاً «عيار 21»."

    note = ""
    if (name := unsupported_currency(q)):
        note = f"_ما عندي سعر صرف موثوق لـ{name} بالتطبيق، فهاي الأرقام بال{c.name}._\n\n"
    elif _has(q, ["ليره", "ليرات"]) and not _has(q, ["تركي", "ذهب", "دهب", "انجليزي", "انكليزي", "رشادي"]):
        note = (f"_إذا قصدك الليرة التركية اكتب «بالليرة التركية». الليرة السورية واللبنانية مش موجودة "
                f"بالتطبيق، فهاي الأرقام بال{c.name}._\n\n")
    return note + _route(q, c, weight)


def _route(q: str, c: _Ctx, weight: float | None) -> str:
    if _has(q, THANKS) and len(q.split()) <= 4:
        return "العفو! إذا عندك سؤال ثاني عن الذهب أنا هون 🪙"
    if _has(q, ["ليره", "ليرات"]) and _has(q, ["ذهب", "دهب", "انجليزي", "انكليزي", "رشادي"]):
        return ans_coins(c)
    if _has(q, ZAKAT):
        return ans_zakat(c, weight)
    if _has(q, ACCURACY):
        return ans_accuracy(c)
    budget = find_budget(q)
    if budget and weight is None and _has(q, BUDGET):
        return ans_budget(c, budget, find_making(q))
    if is_advice(q):
        return ans_advice(c)
    if _has(q, FORECAST):
        return ans_forecast(c, find_horizon(q), weight)
    if weight:
        return ans_value(c, weight, find_making(q))
    if _has(q, AUTHENTIC):
        return ans_authentic(c)
    if _has(q, COLOR):
        return ans_color(c)
    if _has(q, KARATS_Q):
        return ans_karats(c)
    if _has(q, WHY):
        return ans_why(c)
    if _has(q, SOURCES):
        return ans_sources(c)
    if _has(q, PRICE):
        return ans_price(c)
    if _has(q, GREET):
        return ans_greet(c)
    return ans_unknown(c)
