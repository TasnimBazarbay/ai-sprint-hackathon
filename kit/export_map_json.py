"""Экспорт прогнозов модели для фронтенда (карта MapLibre/Leaflet).

Запуск:  python export_map_json.py            -> data/map_data.json
Если есть интернет, берётся реальный прогноз погоды Атырау (Open-Meteo), иначе — синтетический.

Структура JSON (контракт для фронтенда):
{
  "generated_at": "...", "weather_source": "open-meteo" | "synthetic",
  "legend": {"норма": "#22c55e", "внимание": "#f59e0b", "тревога": "#ef4444"},
  "scenarios": {"base": "Обычный день", ...},
  "times": {"now": "Сейчас", "plus6": "Через 6 часов", "tomorrow": "Завтра"},
  "districts": [
    {"id": "taskala", "name": "Таскала", "feeder": "...", "lat": .., "lon": .., "coords_approx": true,
     "threshold_mw": 8.43,
     "scenarios": {
        "base": {
           "now":      {"status": "тревога", "peak_mw": .., "peak_time": "21:00", "p_exceed": 0.97, "pct_of_threshold": 1.03,
                        "temp_c": -7, "text_ru": "...", "text_kz": "..."},
           "plus6": {...}, "tomorrow": {...},
           "series": [{"time": "...", "forecast": .., "low": .., "high": .., "p": .., "temp": ..}, ... 48 часов]
        }, ...
     }}
  ]
}
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

import energy

COLORS = {"норма": "#22c55e", "внимание": "#f59e0b", "тревога": "#ef4444"}

# ПРИМЕРНЫЕ координаты центров микрорайонов — поправьте по карте!
DISTRICTS = {
    "Таскала — фидер 10 кВ": ("taskala", "Таскала", 47.090, 51.855),
    "Нурсая — фидер 10 кВ": ("nursaya", "Нурсая", 47.120, 51.960),
    "Балыкшы — фидер 10 кВ": ("balykshy", "Балыкшы", 47.065, 51.880),
    "Жулдыз — фидер 10 кВ": ("zhuldyz", "Жулдыз", 47.140, 51.905),
}

SCENARIOS = {
    "base": "Обычный прогноз",
    "frost": "Мороз −30 °C",
    "heat": "Жара +45 °C",
    "peak": "Час пик: потребление +15%",
    "substation": "Авария на подстанции: сеть держит на 20% меньше",
}
TIMES = {"now": ("Сейчас", 0, 6), "plus6": ("Через 6 часов", 6, 12), "tomorrow": ("Завтра", 24, 48)}
HOURS = 48


def forecast48(model, df, origin, th, t):
    """48 ч: первые 24 ч — прямой прогноз, следующие 24 ч — второй шаг от прогноза (рекурсивно)."""
    f1 = model.predict(df, origin, 24, th, t[:24])
    ext = pd.concat([df.iloc[: origin + 1], pd.DataFrame({"time": f1.time, "load_mw": f1.forecast, "temp": f1.temp})], ignore_index=True)
    f2 = model.predict(ext, origin + 24, 24, th, t[24:48])
    k = np.sqrt(2)  # второй шаг менее точен — расширяем интервал
    f2["low"] = f2.forecast - (f2.forecast - f2.low) * k
    f2["high"] = f2.forecast + (f2.high - f2.forecast) * k
    return pd.concat([f1, f2], ignore_index=True)


def summarize(name, fc, thr, p_alert=0.5, ref_time=None):
    lvl, ru, kz = energy.alert_text(name, fc.reset_index(drop=True), thr, p_alert, ref_time=ref_time)
    pk = fc.loc[fc.forecast.idxmax()]
    return {"status": lvl, "color": COLORS[lvl], "peak_mw": round(float(pk.forecast), 2), "peak_time": pk.time.strftime("%d.%m %H:%M"),
            "p_exceed": round(float(fc.p_exceed.max()), 3), "pct_of_threshold": round(float(pk.forecast / thr), 3),
            "temp_c": round(float(fc.temp.mean()), 1), "text_ru": ru, "text_kz": kz}


_MODELS = {}  # (участок, дата) -> модель: обучение на данных до начала теста не меняется в течение дня


def fitted(name, df, thr, ts, max_iter=400):
    key = (name, str(df.time.iloc[-1].date()), round(thr, 3), max_iter)
    if key not in _MODELS:
        _MODELS[key] = energy.PeakForecaster(max_iter=max_iter).fit(df, ts, threshold=thr)
    return _MODELS[key]


def scenario_forecast(model, df, origin, thr, base_t, sk):
    """Прогноз на 48 ч для сценария «что если»."""
    t = np.asarray(base_t, float).copy()
    th = thr
    if sk == "frost":
        t = np.minimum(t, -30 + (t - t.mean()) * 0.3)
    if sk == "heat":
        t = 45 + (t - t.max())
    if sk == "substation":
        th = round(thr * 0.8, 2)
    fc = forecast48(model, df, origin, th, t)
    if sk == "peak":
        fc[["forecast", "low", "high"]] *= 1.15
        from scipy.stats import norm
        fc["p_exceed"] = 1 - norm.cdf((th - fc.forecast) / model.sigma[np.arange(HOURS) % 24])
    return fc, th


def build_transformers(result, now, base_t):
    """12 ТП: у каждой своя модель ИИ; координаты условные — точки внутри своего района."""
    idx = {d["feeder"]: i for i, d in enumerate(result["districts"])}
    out = []
    for name, p in energy.TRANSFORMERS.items():
        di = idx[p["feeder"]]
        dd = result["districts"][di]
        k = int(name.split("ТП-")[1][2]) - 1          # ТП-101 -> 0, ТП-102 -> 1 ...
        df = energy.synthetic_load(name, end=now + pd.Timedelta(hours=1))
        thr = energy.default_threshold(df)
        ts = int(np.searchsorted(df.time.values, np.datetime64(energy.TEST_START)))
        model = fitted(name, df, thr, ts, 200)
        origin = len(df) - 1
        a = k * 2.1 + di * 0.7
        r = 0.45 + 0.2 * k                             # км от центра района
        kx = 111.32 * np.cos(np.radians(dd["lat"]))
        t = {"name": name.split(" · ")[0], "district": di, "kind": "transformer", "coords_approx": True,
             "lat": round(dd["lat"] + r * np.sin(a) / 110.57, 5), "lon": round(dd["lon"] + r * np.cos(a) / kx, 5),
             "threshold_mw": round(thr, 2), "scenarios": {}}
        for sk in SCENARIOS:
            fc, th = scenario_forecast(model, df, origin, thr, base_t, sk)
            t["scenarios"][sk] = {tk: {kk: v for kk, v in summarize(name, fc.iloc[a_:b_], th, ref_time=df.time.iloc[origin]).items() if kk not in ("text_ru", "text_kz")}
                                  for tk, (_, a_, b_) in TIMES.items()}
        out.append(t)
    return out


def build(weather=None, fetch=True):
    """Возвращает словарь для карты (тот же формат, что map_data.json)."""
    now = pd.Timestamp.now(tz="Asia/Aqtobe").tz_localize(None).floor("h")
    w = weather if weather is not None else (energy.fetch_weather_forecast(HOURS) if fetch else None)
    result = {"generated_at": now.isoformat(), "weather_source": "open-meteo" if w is not None else "synthetic",
              "data_note": "Нагрузка — синтетические данные по климату Атырау; координаты районов примерные.",
              "legend": COLORS, "scenarios": SCENARIOS, "times": {k: v[0] for k, v in TIMES.items()}, "districts": []}
    for feeder, (did, name, lat, lon) in DISTRICTS.items():
        df = energy.synthetic_load(feeder, end=now + pd.Timedelta(hours=1))
        thr = energy.default_threshold(df)
        ts = int(np.searchsorted(df.time.values, np.datetime64(energy.TEST_START)))
        model = fitted(feeder, df, thr, ts)
        origin = len(df) - 1
        base_t = w.temp.values[:HOURS] if w is not None else None
        if base_t is None or len(base_t) < HOURS:
            base_t = energy.synthetic_temperature(pd.date_range(df.time.iloc[-1], periods=HOURS + 1, freq="h")[1:])
        d = {"id": did, "name": name, "feeder": feeder, "lat": lat, "lon": lon, "coords_approx": True,
             "threshold_mw": thr, "scenarios": {}}
        for sk in SCENARIOS:
            fc, th = scenario_forecast(model, df, origin, thr, base_t, sk)
            sc = {k: summarize(name, fc.iloc[a:b], th, ref_time=df.time.iloc[origin]) for k, (_, a, b) in TIMES.items()}
            sc["threshold_mw"] = th
            sc["series"] = [{"time": r.time.isoformat(), "forecast": round(r.forecast, 3), "low": round(r.low, 3), "high": round(r.high, 3),
                             "p": round(float(r.p_exceed), 3), "temp": round(float(r.temp), 1)} for r in fc.itertuples()]
            d["scenarios"][sk] = sc
        result["districts"].append(d)
    result["transformers"] = build_transformers(result, now, base_t)
    return result


def main(out="data/map_data.json"):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    result = build()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("saved", out)
    for d in result["districts"]:
        print(d["name"], {s: d["scenarios"][s]["now"]["status"] for s in SCENARIOS})


if __name__ == "__main__":
    main()
