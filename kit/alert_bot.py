"""Бот-предупреждение для канала дежурной смены: Telegram-тревоги по прогнозам модели «Жарық Сақшы».

Риск НЕ считается формулой: бот берёт статус, вероятность превышения и пик из прогнозов
ML-модели (export_map_json.build() или kit/data/map_data.json). Нагрузка в данных синтетическая.

Подготовка (один раз):
  1. @BotFather → /revoke → выбрать бота → получить НОВЫЙ токен (старый был в открытом коде).
  2. Добавить бота администратором в канал @zharyk_saqshy_atyrau (право «публиковать сообщения»).
  3. Токен — только в переменную окружения, не в код и не в чат:
       Windows:      set TELEGRAM_TOKEN=новый_токен
       Mac/Linux:    export TELEGRAM_TOKEN=новый_токен
     (подходит и имя BOT_TOKEN). Канал по умолчанию @zharyk_saqshy_atyrau, другой — TELEGRAM_CHAT_ID.

Запуск (из папки kit):
  python alert_bot.py --dry-run          # показать сообщения в консоли, ничего не отправлять
  python alert_bot.py --demo             # для защиты: сразу отправить тревоги на вечер (+6 ч)
  python alert_bot.py                    # дежурный режим: проверка каждые 15 минут
  python alert_bot.py --scenario heat    # «что если»: base | frost | heat | peak | substation
  python alert_bot.py --lang kz          # сообщения на казахском (по умолчанию оба языка)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
MAP_JSON = HERE / "data" / "map_data.json"
TOKEN = os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "@zharyk_saqshy_atyrau"
CHECK_EVERY = 15 * 60
TIME_KZ = {"now": "қазір", "plus6": "6 сағаттан кейін", "tomorrow": "ертең"}


def load_forecasts(fresh: bool) -> dict:
    """Свежий прогноз модели; если не получилось — последний сохранённый map_data.json."""
    if fresh:
        try:
            sys.path.insert(0, str(HERE))
            import export_map_json
            data = export_map_json.build()
            MAP_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return data
        except Exception as e:  # нет интернета, долгое обучение и т.п.
            print("Не удалось пересчитать прогноз, беру сохранённый:", e)
    return json.loads(MAP_JSON.read_text(encoding="utf-8"))


def alerts(md: dict, scenario: str, moment: str, min_p: float) -> list:
    """Районы и ТП, где модель даёт тревогу (или вероятность превышения ≥ min_p)."""
    out = []
    for d in md["districts"]:
        m = d["scenarios"][scenario][moment]
        if m["status"] == "тревога" or m["p_exceed"] >= min_p:
            out.append({"key": d["id"], "kind": "district", "name": d["name"], "m": m,
                        "thr": d["scenarios"][scenario]["threshold_mw"]})
    for t in md.get("transformers", []):
        m = t["scenarios"][scenario][moment]
        if m["status"] == "тревога" or m["p_exceed"] >= min_p:
            out.append({"key": t["name"], "kind": "tp", "name": f'{t["name"]} · {md["districts"][t["district"]]["name"]}',
                        "m": m, "thr": t["threshold_mw"]})
    return out


def message(a: dict, md: dict, scenario: str, moment: str, lang: str) -> str:
    m = a["m"]
    hour = m["peak_time"][6:]
    ru = (f"⚠️ Жарық Сақшы · {a['name']}\n"
          f"Риск перегрузки ({md['times'][moment].lower()}): {round(m['p_exceed'] * 100)}%\n"
          f"Пик ≈ {m['peak_mw']} МВт около {hour} — {round(m['pct_of_threshold'] * 100)}% от допустимой нагрузки {a['thr']} МВт\n")
    if a["kind"] == "district" and m.get("text_ru"):
        ru += m["text_ru"] + "\n"
    else:
        ru += "Рекомендация: подготовить перевод части нагрузки, предупредить дежурную бригаду.\n"
    if scenario != "base":
        ru += f"Сценарий: {md['scenarios'][scenario]}\n"
    ru += "Прогноз ML-модели «Жарық Сақшы» · нагрузка синтетическая"
    kz = (f"⚠️ Жарық Сақшы · {a['name']}\n"
          f"Асқын жүктеме қаупі ({TIME_KZ[moment]}): {round(m['p_exceed'] * 100)}%\n"
          f"Шың ≈ {m['peak_mw']} МВт, {hour} шамасында — рұқсат етілген {a['thr']} МВт-тың {round(m['pct_of_threshold'] * 100)}%\n")
    kz += (m["text_kz"] + "\n") if a["kind"] == "district" and m.get("text_kz") else \
        "Ұсыныс: жүктеменің бір бөлігін ауыстыруға дайындалу, кезекші бригаданы ескерту.\n"
    kz += "«Жарық Сақшы» ML-моделінің болжамы · жүктеме синтетикалық"
    return {"ru": ru, "kz": kz, "both": ru + "\n\n" + kz}[lang]


def send(text: str, dry: bool):
    print("-" * 50 + "\n" + text)
    if dry:
        return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text}, timeout=15)
    if not r.ok or not r.json().get("ok"):
        print("Telegram ответил ошибкой:", r.text[:300])


def main():
    ap = argparse.ArgumentParser(description="Тревоги в Telegram по прогнозам модели «Жарық Сақшы»")
    ap.add_argument("--dry-run", action="store_true", help="только показать сообщения")
    ap.add_argument("--demo", action="store_true", help="для защиты: один раз отправить тревоги на вечер (+6 ч)")
    ap.add_argument("--once", action="store_true", help="одна проверка и выход")
    ap.add_argument("--moment", choices=["now", "plus6", "tomorrow"], default="now")
    ap.add_argument("--scenario", choices=["base", "frost", "heat", "peak", "substation"], default="base")
    ap.add_argument("--lang", choices=["ru", "kz", "both"], default="both")
    ap.add_argument("--min-p", type=float, default=0.5, help="порог вероятности превышения (0–1), по умолчанию 0.5")
    ap.add_argument("--districts-only", action="store_true", help="без отдельных ТП")
    ap.add_argument("--cached", action="store_true", help="не пересчитывать, взять сохранённый data/map_data.json (быстро, но может быть устаревшим)")
    args = ap.parse_args()
    if args.demo:
        args.moment, args.once, args.districts_only = "plus6", True, True
    if not args.dry_run and not TOKEN:
        sys.exit("Нет токена. Задайте TELEGRAM_TOKEN (см. начало файла) или запустите с --dry-run.")

    alerted, names = set(), {}
    first = True
    while True:
        try:
            if first:
                print("Считаю свежий прогноз моделей (на ноутбуке ≈ 40 с)…" if not args.cached else "Беру сохранённый прогноз.")
            md = load_forecasts(fresh=not args.cached)
            if first:
                print("Прогноз от", md["generated_at"].replace("T", " "))
            al = alerts(md, args.scenario, args.moment, args.min_p)
            if args.districts_only:
                al = [a for a in al if a["kind"] == "district"]
            if first:
                n_d = sum(a["kind"] == "district" for a in al)
                tp_part = "" if args.districts_only else f", ТП {len(al) - n_d} из {len(md.get('transformers', []))}"
                send(f"Жарық Сақшы следит за сетью Атырау · прогноз от {md['generated_at'][8:10]}.{md['generated_at'][5:7]} {md['generated_at'][11:16]}\n"
                     f"Тревога ({md['times'][args.moment].lower()}): районов {n_d} из {len(md['districts'])}{tp_part}", args.dry_run)
            keys = {a["key"] for a in al}
            names.update({a["key"]: a["name"] for a in al})
            for a in al:
                if a["key"] not in alerted:
                    send(message(a, md, args.scenario, args.moment, args.lang), args.dry_run)
                    time.sleep(0.5)
            for k in alerted - keys:
                send(f"✅ Жарық Сақшы · {names.get(k, k)}: риск снизился, тревога снята\n"
                     f"✅ {names.get(k, k)}: қауіп азайды, дабыл алынды", args.dry_run)
            alerted = keys
        except Exception as e:
            print("Ошибка:", e)
        first = False
        if args.once:
            break
        time.sleep(CHECK_EVERY)


if __name__ == "__main__":
    main()
