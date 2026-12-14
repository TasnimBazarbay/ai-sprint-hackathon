"""Telegram-бот для демо: житель пишет жалобу — бот классифицирует и отвечает.

1. В Telegram откройте @BotFather -> /newbot -> скопируйте токен.
2. export TELEGRAM_TOKEN=...   (Windows: set TELEGRAM_TOKEN=...)
3. python bot.py
Работает на long polling, без вебхуков и сервера.
"""
import json
import os
import time
import urllib.parse
import urllib.request

import appeals

TOKEN = os.environ["TELEGRAM_TOKEN"]
API = f"https://api.telegram.org/bot{TOKEN}/"


def call(method, **params):
    data = urllib.parse.urlencode(params).encode()
    with urllib.request.urlopen(API + method, data=data, timeout=60) as r:
        return json.loads(r.read())


def main():
    offset = 0
    print("Бот запущен")
    while True:
        try:
            upd = call("getUpdates", offset=offset, timeout=50)
            for u in upd.get("result", []):
                offset = u["update_id"] + 1
                msg = u.get("message") or {}
                text = msg.get("text")
                if not text:
                    continue
                if text.startswith("/start"):
                    reply = "Сәлеметсіз бе! Опишите проблему (свет, вода, дороги, мусор...) на казахском или русском."
                else:
                    r = appeals.classify(text)
                    reply = (f"Категория: {r['category']}\nСрочность: {r['urgency']}\n"
                             f"Передано: {r['owner']}\n\n{r['reply_ru']}\n\n{r['reply_kz']}")
                call("sendMessage", chat_id=msg["chat"]["id"], text=reply)
        except Exception as e:
            print("ошибка:", e)
            time.sleep(3)


if __name__ == "__main__":
    main()
