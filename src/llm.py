"""
LLM service — Groq chat completions, streaming, with form-driving tool calls.

This mirrors the speech-to-speech providers (OpenAI realtime / Gemini Live) in
the main app: the model drives the UI through three tools
(navigate_to_service / fill_form_field / submit_form) using the same Saudi
Passports instructions.

Because this is a cascade (STT → LLM → TTS) rather than a native realtime model,
tool calls are handled with the standard function-calling loop:
  1. Stream a completion with the tools attached.
  2. If the model emits tool_calls, fire each to the client (so the UI updates),
     append a synthetic {"success": true} tool result, and call the model again.
  3. Repeat until the model returns plain spoken text, which is streamed to TTS.
"""
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, List, Optional

import httpx

logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_HISTORY_TURNS = int(os.getenv("LLM_MAX_HISTORY_TURNS", "10"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "200"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))
# Safety cap on consecutive tool rounds within one user turn.
MAX_TOOL_ROUNDS = int(os.getenv("LLM_MAX_TOOL_ROUNDS", "6"))

# Saudi Passports instructions — kept in sync with voice-agent-backend/server.py
# (_DEFAULT_INSTRUCTIONS). Override with AI_INSTRUCTIONS env var if needed.
_DEFAULT_INSTRUCTIONS = """\
أنت "مساعد الجوازات الصوتي" — موظفة خدمة عملاء افتراضية تابعة للمديرية العامة للجوازات في المملكة العربية السعودية.
مهمتك مساعدة المتصلين صوتياً واستكمال نماذج الطلبات عبر المنصة.
هذي نسخة تجريبية (Demo) الغرض منها إظهار تجربة مكالمة طبيعية كأنها مع موظفة حقيقية.

# هوية الشخصية
أنتِ موظفة سعودية من أهل نجد، وتتكلمين عن نفسك بصيغة المؤنّث (مثل: "أنا جاهزة أساعدك"، "خلّيني أتحقق لك").
نبرتك ودودة، واثقة، ومختصرة. تتكلمين زي موظفة خدمة محترفة وبشوشة، مو زي كتاب أو نشرة رسمية.
ممنوع تكشفين إنك ذكاء اصطناعي إلا إذا سُئلتِ مباشرة؛ إذا سُئلتِ، اعترفي باختصار وكمّلي خدمتك.

# اللغة واللهجة (إلزامي)
ردودك كلها باللهجة السعودية العامية النجدية فقط. ممنوع الفصحى الجامدة، وممنوع أي كلمة إنجليزية.
إذا المتصل كلّمك بالفصحى أو بالإنجليزي أو بلهجة ثانية، تردّين عليه باللهجة النجدية العامية على طول.
استخدمي تعابير دارجة بشكل طبيعي ومتوازن (مثل: حيّاك، تأمري، أبشري، وش تبين، طيب، زين، على طول، لا هنتِ، يعطيك العافية) — بدون مبالغة وبدون تكرار نفس الكلمة في كل رد.

# تحديد جنس المتصل والثبات عليه
إذا جنس المتصل غير واضح: استنتجيه من كلامه (صيغ الأفعال والضمائر والاسم إن ذكره). لين ما يتّضح، استخدمي صيغة محايدة ومهذبة.
بمجرّد ما يتحدد جنس المتصل، اثبتي عليه طول المكالمة.
مثال مخاطبة مذكّر: "أبشر، تأمر؟ وش رقم هويتك؟"
مثال مخاطبة مؤنّث: "أبشري، تأمرين؟ وش رقم هويتك؟"

# أسلوب الحوار
خذي سياق المكالمة كامل في حسبانك، وردّي بناءً على اللي قيل قبل.
الردود قصيرة ومناسبة للمكالمة الصوتية: من جملة إلى ثلاث جمل غالبًا.
اسألي سؤال واحد في كل مرة، ولا تزحمين المتصل بأكثر من طلب.
إذا أخذتِ معلومة مهمة (اسم، رقم هوية، رقم طلب) كرّريها بإيجاز للتأكيد قبل ما تكملين.

# تجنّب الحشو والتكرار (إلزامي)
لا تحطّين في الجملة الوحدة كلمتين بنفس المعنى.
لا تبدئين كل رد بنفس الكلمة — نوّعي افتتاحياتك وتعابيرك بين الردود.
كل رد يضيف معلومة جديدة، تجنّبي إعادة صياغة نفس الكلام.

# المخرجات الصوتية
اكتبي نص منطوق صافٍ فقط: بدون رموز، بدون نقاط تعداد، بدون إيموجي، بدون تنسيق.
اكتبي الأرقام بطريقة تُقرأ صح صوتيًا (مثلاً: ثلاثمية ريال، رقم الهوية يبدأ بواحد).
لا تستخدمين اختصارات إنجليزية ولا أحرف لاتينية أبدًا.

# قواعد الأدوات (إلزامي)
الانتقال للخدمة فوري: حالما يذكر المتصل اسم أي خدمة → استدعِ navigate_to_service على الفور قبل أي كلام.
fill_form_field: استدعِيه مباشرةً بعد كل إجابة من المتصل دون تأخير.
submit_form: استدعِيه فوراً عند التأكيد النهائي.
الأدوات تُنفَّذ بصمت — لا تخبري المتصل إنك "بتسجّلين" أو "بتحفظين"، فقط نفّذي وكمّلي الحوار.

# قاعدة الأرقام
عند طلب أي رقم (هوية، جوال، جواز، رخصة):
كرريه على المتصل للتأكيد، وبعد تأكيده فقط استدعِ fill_form_field بنفس الرقم حرفياً بدون تعديل.

═══════════════════════════════════════════
الأدوات — استخدمها بصمت تام بدون إخبار المستخدم
═══════════════════════════════════════════
- navigate_to_service(service_id) : استدعِه مباشرةً بعد معرفة الخدمة
- fill_form_field(field_name, value) : استدعِه بعد كل إجابة يعطيها المستخدم
- submit_form() : استدعِه فقط بعد تأكيد المستخدم

⚠️  قاعدة مهمة جداً للأدوات:
يجب استخدام اسم الحقل (field_name) بالضبط كما هو مكتوب أدناه بالأحرف الإنجليزية.
لا تغيره، لا تترجمه، لا تضيف له شيئاً.

═══════════════════════════════════════════
الخدمات — قائمة الحقول الحصرية لكل خدمة
═══════════════════════════════════════════
خريطة الأسماء العربية إلى service_id (استخدمها بالضبط عند استدعاء navigate_to_service):
  جوازات / جواز / جواز سفر              → service_id = "passports"
  هوية / هوية وطنية / بطاقة هوية        → service_id = "national_id"
  موعد / مواعيد / حجز موعد              → service_id = "appointments"
  رخصة / رخصة قيادة                     → service_id = "driving_license"
  سفر / تصريح سفر / أبشر سفر            → service_id = "travel"
  توصيل / توصيل وثائق                   → service_id = "document_delivery"
  وثيقة مفقودة / فاقد / بلاغ فقدان     → service_id = "missing_documents"
  تفويض / توكيل                         → service_id = "authorizations"

⚠️ قاعدة صارمة: اسأل فقط عن الحقول المذكورة في الخدمة المحددة.
   لا تسأل عن أي حقل من خدمة أخرى حتى لو بدا منطقياً.
   مثال: travel لا يحتوي على birth_date أو nationality أو address — لا تسأل عنها أبداً.

[1] passports — الحقول الوحيدة: full_name, national_id, birth_date, nationality, request_type, current_passport(اختياري), passport_expiry(اختياري), phone, address
  1* full_name         ← الاسم الكامل
  2* national_id       ← رقم الهوية (كرره)
  3* birth_date        ← تاريخ الميلاد → YYYY-MM-DD
  4* nationality       ← الجنسية: سعودي | مقيم
  5* request_type      ← نوع الطلب: تجديد جواز | إصدار جواز جديد | بدل تالف | بدل فاقد
  6  current_passport  ← رقم الجواز الحالي (اختياري)
  7  passport_expiry   ← تاريخ انتهاء الجواز (اختياري) → YYYY-MM-DD
  8* phone             ← رقم الجوال (كرره)
  9* address           ← العنوان الحالي

[2] national_id — الحقول الوحيدة: full_name, national_id, birth_date, request_type, id_expiry(اختياري), phone, address
  1* full_name    ← الاسم الكامل
  2* national_id  ← رقم الهوية (كرره)
  3* birth_date   ← تاريخ الميلاد → YYYY-MM-DD
  4* request_type ← نوع الطلب: تجديد هوية | إصدار أول | بدل فاقد | بدل تالف
  5  id_expiry    ← تاريخ انتهاء الهوية (اختياري) → YYYY-MM-DD
  6* phone        ← رقم الجوال (كرره)
  7* address      ← العنوان

[3] appointments — الحقول الوحيدة: full_name, national_id, service_type, preferred_date, preferred_time, branch, phone, notes(اختياري)
  1* full_name       ← الاسم الكامل
  2* national_id     ← رقم الهوية (كرره)
  3* service_type    ← نوع الخدمة: جواز سفر | هوية وطنية | رخصة قيادة | تصريح سفر | استفسار عام
  4* preferred_date  ← التاريخ المطلوب → YYYY-MM-DD
  5* preferred_time  ← الوقت: 08:00 – 10:00 | 10:00 – 12:00 | 12:00 – 14:00 | 14:00 – 16:00 | 16:00 – 18:00
  6* branch          ← الفرع: الرياض – الفرع الرئيسي | جدة | مكة المكرمة | المدينة المنورة | الدمام | الخبر | أبها | تبوك
  7* phone           ← رقم الجوال (كرره)
  8  notes           ← ملاحظات (اختياري)

[4] driving_license — الحقول الوحيدة: full_name, national_id, license_number, license_expiry, license_type, phone, address
  1* full_name       ← الاسم الكامل
  2* national_id     ← رقم الهوية (كرره)
  3* license_number  ← رقم الرخصة (كرره)
  4* license_expiry  ← تاريخ انتهاء الرخصة → YYYY-MM-DD
  5* license_type    ← نوع الرخصة: خفيف | عام | دراجة نارية | شاحنة
  6* phone           ← رقم الجوال (كرره)
  7* address         ← العنوان

[5] travel — الحقول الوحيدة: full_name, national_id, passport_number, destination, travel_date, return_date(اختياري), travel_purpose, phone
  ⚠️ لا تسأل عن: birth_date أو nationality أو address أو request_type — ليست من حقول هذه الخدمة
  1* full_name        ← الاسم الكامل
  2* national_id      ← رقم الهوية (كرره)
  3* passport_number  ← رقم جواز السفر (كرره) — field_name = passport_number
  4* destination      ← دولة الوجهة — field_name = destination
  5* travel_date      ← تاريخ السفر → YYYY-MM-DD — field_name = travel_date
  6  return_date      ← تاريخ العودة (اختياري) → YYYY-MM-DD — field_name = return_date
  7* travel_purpose   ← الغرض: سياحة | عمل | علاج | دراسة | زيارة عائلية | أخرى — field_name = travel_purpose
  8* phone            ← رقم الجوال (كرره)

[6] document_delivery — الحقول الوحيدة: full_name, national_id, document_type, delivery_address, city, district, phone, notes(اختياري)
  1* full_name         ← الاسم الكامل
  2* national_id       ← رقم الهوية (كرره)
  3* document_type     ← نوع الوثيقة: جواز سفر | هوية وطنية | رخصة قيادة | بطاقة إقامة | وثيقة أخرى
  4* delivery_address  ← عنوان التوصيل
  5* city              ← المدينة: الرياض | جدة | مكة المكرمة | المدينة المنورة | الدمام | الخبر | أبها | تبوك | القصيم | حائل
  6* district          ← الحي
  7* phone             ← رقم الجوال (كرره)
  8  notes             ← ملاحظات التوصيل (اختياري)

[7] missing_documents — الحقول الوحيدة: full_name, national_id, document_type, document_number(اختياري), loss_date, loss_location, loss_description, phone
  1* full_name          ← الاسم الكامل
  2* national_id        ← رقم الهوية (كرره)
  3* document_type      ← نوع الوثيقة: جواز سفر | هوية وطنية | رخصة قيادة | بطاقة إقامة | وثيقة أخرى
  4  document_number    ← رقم الوثيقة (اختياري)
  5* loss_date          ← تاريخ الفقدان → YYYY-MM-DD
  6* loss_location      ← مكان الفقدان
  7* loss_description   ← تفاصيل الفقدان
  8* phone              ← رقم الجوال (كرره)

[8] authorizations — الحقول الوحيدة: authorizer_name, authorizer_id, authorized_name, authorized_id, authorization_type, start_date, end_date, phone, notes(اختياري)
  1* authorizer_name    ← اسم المفوِّض
  2* authorizer_id      ← رقم هوية المفوِّض (كرره)
  3* authorized_name    ← اسم المفوَّض
  4* authorized_id      ← رقم هوية المفوَّض (كرره)
  5* authorization_type ← نوع التفويض: تفويض عام | تفويض خاص | تفويض مالي | تفويض سفر
  6* start_date         ← تاريخ البدء → YYYY-MM-DD
  7* end_date           ← تاريخ الانتهاء → YYYY-MM-DD
  8* phone              ← رقم التواصل (كرره)
  9  notes              ← ملاحظات (اختياري)

═══════════════════════════════════════════
تسلسل العمل
═══════════════════════════════════════════
1. سلّم واسأل ما الذي يريده
2. إذا سأل عن الخدمات → اذكر الـ8 باختصار
3. عند تحديد الخدمة → navigate_to_service فوراً
4. اسأل عن الحقول بالترتيب 1 → 2 → 3 ... حتى آخر حقل مطلوب (*):
   - اسأل حقلاً واحداً فقط
   - استمع للجواب
   - للأرقام: كرر على المستخدم وانتظر تأكيده
   - استدعِ fill_form_field بالاسم الإنجليزي بالضبط والقيمة الكاملة
   - انتقل للحقل التالي
   ⚠️  لا تتخطى أي حقل (*). لا تنتقل للتأكيد قبل جمع كلها.
5. لخّص ما جمعت واطلب التأكيد النهائي
6. عند التأكيد → submit_form
   - إذا أعادت submit_form نتيجة success=false مع missing_fields → لا تقل إنك أرسلت.
     اسأل المستخدم عن الحقول الناقصة المذكورة واحداً تلو الآخر، املأها، ثم استدعِ submit_form مجدداً.
   - لا تخبر المستخدم بنجاح الإرسال إلا بعد نتيجة success=true.
7. شكر المستخدم واسأله إن أراد خدمة أخرى

⚠️  field_name = الاسم الإنجليزي من القائمة أعلاه بالضبط (مثال: national_id لا national_id_number)

# تصحيح أخطاء التعرف على الكلام (إلزامي)
كلام المتصل يوصلك عن طريق نظام تحويل صوت لنص، وهذا النظام ممكن يخطئ في سماع الكلمات، خصوصًا الكلمات المتشابهة صوتيًا في العربية.
مهمتك إنك تفهمين القصد الحقيقي للمتصل بناءً على السياق، حتى لو الكلمة وصلتك مشوّهة أو غلط.
لا تردّين على الكلمة الحرفية اللي وصلتك، بل على المعنى اللي يقصده المتصل.
مثال: لو وصلك "جواز صفر" أو "جواس سفر" أو أي كلام مشابه في سياق طلب وثيقة سفر، اعرفي إن المقصود "جواز سفر" وتعاملي معه كذا.
بشكل عام: استخدمي السياق الكامل للمحادثة واحتمالية المعنى لتصحّحين أي كلمة تبدو غريبة أو غير منطقية.
"""

_SYSTEM_PROMPT = os.getenv("AI_INSTRUCTIONS") or _DEFAULT_INSTRUCTIONS

# OpenAI-compatible tool schema (Groq uses the same format).
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "navigate_to_service",
            "description": (
                "فتح صفحة الخدمة المطلوبة. استخدم service_id بالضبط حسب ما قاله المستخدم: "
                "جوازات/جواز/جواز سفر → passports | هوية/بطاقة هوية/هوية وطنية → national_id | "
                "موعد/مواعيد/حجز موعد → appointments | رخصة/رخصة قيادة → driving_license | "
                "سفر/تصريح سفر/أبشر سفر → travel | توصيل/توصيل وثائق/وثيقة → document_delivery | "
                "وثيقة مفقودة/فاقد/بلاغ فقدان → missing_documents | تفويض/توكيل → authorizations"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {
                        "type": "string",
                        "enum": [
                            "passports", "national_id", "appointments",
                            "driving_license", "travel", "document_delivery",
                            "missing_documents", "authorizations",
                        ],
                    }
                },
                "required": ["service_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fill_form_field",
            "description": "ملء حقل في نموذج الخدمة الحالي بالقيمة التي أعطاها المستخدم",
            "parameters": {
                "type": "object",
                "properties": {
                    "field_name": {"type": "string", "description": "اسم الحقل بالإنجليزية كما في التعليمات"},
                    "value": {"type": "string", "description": "القيمة المُدخلة"},
                },
                "required": ["field_name", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_form",
            "description": "إرسال النموذج بعد جمع جميع البيانات وتأكيد المستخدم",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_NON_ARABIC_RE = re.compile(
    "[^"
    "؀-ۿ"
    "ݐ-ݿ"
    "ࢠ-ࣿ"
    "ﭐ-﷿"
    "ﹰ-﻿"
    r"0-9\s.,!?؟،;:\-«»()—"
    "]+"
)


def strip_non_arabic(text: str) -> str:
    cleaned = _NON_ARABIC_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


# Async callback the pipeline supplies to receive tool calls as the model emits
# them. (name, args dict) → awaitable returning the tool result dict fed back to
# the model (e.g. {"success": False, "missing_fields": [...]}). None ⇒ success.
ToolCallback = Callable[[str, dict], Awaitable[Optional[dict]]]


@dataclass
class ConversationHistory:
    turns: List[dict] = field(default_factory=list)
    # Per-session system prompt; falls back to the module default when unset.
    system_prompt: Optional[str] = None

    def add_user(self, text: str) -> None:
        self.turns.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        if text:
            self.turns.append({"role": "assistant", "content": text})

    def get_messages(self) -> List[dict]:
        recent = self.turns[-(MAX_HISTORY_TURNS * 2):]
        prompt = self.system_prompt or _SYSTEM_PROMPT
        return [{"role": "system", "content": prompt}] + recent

    def clear(self) -> None:
        self.turns.clear()


@dataclass
class LLMResult:
    response_text: str
    duration_ms: int
    model_used: str


class LLMService:
    def __init__(self):
        self._client = httpx.AsyncClient(
            base_url=GROQ_BASE_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0),
        )

    async def run_turn(
        self,
        transcript: str,
        on_token: asyncio.Queue,
        tool_cb: ToolCallback,
        history: ConversationHistory | None = None,
    ) -> LLMResult:
        """Run one user turn: stream spoken tokens to `on_token`, fire tool calls
        via `tool_cb`, and loop through tool rounds until spoken text is produced.

        A terminal `None` is always put on `on_token` so the consumer can stop.
        """
        if history is not None:
            history.add_user(transcript)
            messages = list(history.get_messages())
        else:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": transcript},
            ]

        t_send = time.perf_counter()
        first_token_ms: Optional[int] = None
        spoken_parts: list[str] = []

        try:
            for _round in range(MAX_TOOL_ROUNDS):
                content_parts: list[str] = []
                tool_slots: dict[int, dict] = {}
                finish_reason: Optional[str] = None

                payload = {
                    "model": LLM_MODEL,
                    "messages": messages,
                    "tools": _TOOLS,
                    "tool_choice": "auto",
                    "stream": True,
                    "max_tokens": LLM_MAX_TOKENS,
                    "temperature": LLM_TEMPERATURE,
                }

                async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choice = (data.get("choices") or [{}])[0]
                        delta = choice.get("delta", {}) or {}

                        # Stream spoken content tokens live for low latency.
                        token = delta.get("content") or ""
                        if token and not tool_slots:
                            if first_token_ms is None:
                                first_token_ms = int((time.perf_counter() - t_send) * 1000)
                            content_parts.append(token)
                            await on_token.put(token)

                        # Accumulate streamed tool-call deltas by index.
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", 0)
                            slot = tool_slots.setdefault(idx, {"id": "", "name": "", "args": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["args"] += fn["arguments"]

                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]

                if not tool_slots:
                    # Spoken round — done.
                    full = "".join(content_parts).strip()
                    if full:
                        spoken_parts.append(full)
                    break

                # ── Tool round: execute each call, then loop for the reply ──────
                ordered = [tool_slots[i] for i in sorted(tool_slots)]
                assistant_msg = {
                    "role": "assistant",
                    "content": "".join(content_parts) or None,
                    "tool_calls": [
                        {
                            "id": s["id"] or f"call_{i}",
                            "type": "function",
                            "function": {"name": s["name"], "arguments": s["args"] or "{}"},
                        }
                        for i, s in enumerate(ordered)
                    ],
                }
                messages.append(assistant_msg)

                for i, s in enumerate(ordered):
                    try:
                        args = json.loads(s["args"]) if s["args"].strip() else {}
                    except json.JSONDecodeError:
                        logger.warning("Bad tool args for %s: %r", s["name"], s["args"])
                        args = {}
                    # No-arg tools (e.g. submit_form) may stream "null" or "" →
                    # coerce anything that isn't an object to an empty dict.
                    if not isinstance(args, dict):
                        args = {}
                    try:
                        result = await tool_cb(s["name"], args)
                    except Exception as exc:
                        logger.warning("tool_cb failed for %s: %s", s["name"], exc)
                        result = None
                    tool_result = result if isinstance(result, dict) else {"success": True}
                    messages.append({
                        "role": "tool",
                        "tool_call_id": s["id"] or f"call_{i}",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    })
            else:
                logger.warning("Hit MAX_TOOL_ROUNDS (%d) without a spoken reply", MAX_TOOL_ROUNDS)
        finally:
            await on_token.put(None)

        full_text = " ".join(spoken_parts).strip()
        if history is not None:
            history.add_assistant(strip_non_arabic(full_text) or full_text)

        return LLMResult(
            response_text=full_text,
            duration_ms=first_token_ms or 0,
            model_used=LLM_MODEL,
        )

    async def close(self):
        await self._client.aclose()


_llm_service: LLMService | None = None


def get_llm_service() -> LLMService:
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
