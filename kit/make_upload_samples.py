"""Синтетические CSV для загрузки в приложение (боковая панель → «Свои данные»).

Каждый файл — почасовая нагрузка участка (МВт) и температура за 2026 год
в формате time, load_mw, temp. Данные СИНТЕТИЧЕСКИЕ: тот же генератор, что и для
основных участков (energy._synthetic_full), но у каждого района свой характер.

Запуск:  cd kit && python make_upload_samples.py  ->  data/upload_samples/*.csv
"""
import os

import energy

# характер района: base — средняя нагрузка, heat/cold — чувствительность к жаре/морозу,
# growth — рост за год (новые ЖК), noise — «шум» потребления
SAMPLES = {
    "avangard":    ("Авангард — много кондиционеров, летние пики",     {"base": 6.5, "heat": 0.24, "cold": 0.07, "growth": 0.09, "noise": 0.14, "seed": 501}),
    "zhilgorodok": ("Жилгородок — старая сеть, зимние пики от обогревателей", {"base": 5.5, "heat": 0.10, "cold": 0.16, "growth": 0.03, "noise": 0.13, "seed": 502}),
    "saryarka":    ("Сарыарка — быстро растёт, новые ЖК",               {"base": 4.0, "heat": 0.15, "cold": 0.10, "growth": 0.30, "noise": 0.11, "seed": 503}),
    "khimposelok": ("Химпоселок — ровная нагрузка, мало пиков",        {"base": 5.0, "heat": 0.07, "cold": 0.06, "growth": 0.02, "noise": 0.10, "seed": 504}),
    "bereke":      ("Береке — частный сектор, вечерние пики",          {"base": 3.5, "heat": 0.13, "cold": 0.13, "growth": 0.07, "noise": 0.15, "seed": 505}),
}


def main(out="data/upload_samples", start="2026-01-01", end="2026-12-15"):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(out, exist_ok=True)
    for key, (title, params) in SAMPLES.items():
        name = f"Синтетика · {title}"
        energy.TRANSFORMERS[name] = params          # генератор берёт параметры по имени участка
        df = energy.synthetic_load(name, end=end)
        df = df[df.time >= start].reset_index(drop=True)
        path = f"{out}/upload_{key}.csv"
        df.to_csv(path, index=False)
        print(f"{path}: {len(df)} строк, нагрузка {df.load_mw.min():.2f}–{df.load_mw.max():.2f} МВт · {title}")


if __name__ == "__main__":
    main()
