"""Единая обёртка над LLM.

Порядок выбора провайдера:
1. ANTHROPIC_API_KEY  -> Claude (модель из LLM_MODEL, по умолчанию claude-haiku-5-5)
2. OPENAI_API_KEY     -> любой OpenAI-совместимый API (OpenAI, Gemini, Groq, OpenRouter...)
                         адрес задаётся в OPENAI_BASE_URL, модель в LLM_MODEL
3. Ключей нет / нет интернета -> офлайн-режим (правила и ключевые слова).
   Демо не умрёт, даже если на площадке пропадёт Wi-Fi.
"""
import json
import os
import re

PROVIDER = None
if os.getenv("ANTHROPIC_API_KEY"):
    PROVIDER = "anthropic"
elif os.getenv("OPENAI_API_KEY"):
    PROVIDER = "openai"


def provider_name() -> str:
    return PROVIDER or "offline"


def chat(system: str, user: str, max_tokens: int = 1200) -> str:
    """Возвращает текст ответа модели. Бросает исключение, если провайдера нет."""
    if PROVIDER == "anthropic":
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=os.getenv("LLM_MODEL", "claude-haiku-5-5"),
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    if PROVIDER == "openai":
        from openai import OpenAI

        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        resp = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""
    raise RuntimeError("Нет API-ключа: работает офлайн-режим")


def chat_json(system: str, user: str, max_tokens: int = 1200) -> dict:
    """Просит модель вернуть JSON и аккуратно его достаёт из ответа."""
    text = chat(system + "\nОтвечай ТОЛЬКО валидным JSON без пояснений.", user, max_tokens)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"Модель вернула не JSON: {text[:200]}")
    return json.loads(m.group(0))
