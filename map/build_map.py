"""Собирает map/index.html: вшивает kit/data/map_data.json прямо в страницу.

Зачем: браузер не даёт странице, открытой двойным щелчком (file://), прочитать
соседний JSON. Вшитые данные открываются локально без сервера.

Запуск из корня репозитория:
    python kit/export_map_json.py   # (по желанию) обновить прогнозы модели
    python map/build_map.py         # собрать map/index.html
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "kit" / "data" / "map_data.json"
TPL = Path(__file__).with_name("template.html")
OUT = Path(__file__).with_name("index.html")


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TPL.read_text(encoding="utf-8").replace("/*__MAPDATA__*/null", payload, 1)
    OUT.write_text(html, encoding="utf-8")
    print(f"Готово: {OUT.relative_to(ROOT)}  (районов: {len(data['districts'])}, данные от {data['generated_at']})")


if __name__ == "__main__":
    main()
