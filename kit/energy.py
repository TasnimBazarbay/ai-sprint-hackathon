"""Кейс 3: прогноз пиковой нагрузки на участок электросети Атырау.

Данные: СИНТЕТИЧЕСКИЕ (на защите говорим это прямо), но построены по реальной логике города:
- климат Атырау: январь около −8 °C, июль около +27 °C, летом до +40 и выше;
- летом нагрузку разгоняют кондиционеры, зимой — электрообогреватели;
- утренний и вечерний пики, выходные ниже, рост нагрузки из-за новых ЖК.
Погода на ближайшие часы — реальная (Open-Meteo), если есть интернет.
"""
from __future__ import annotations

import json
import math
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ATYRAU = (47.1, 51.92)

# Участки сети (фидеры) по районам с самым большим числом жалоб в «109»
FEEDERS = {
    "Таскала — фидер 10 кВ": {"base": 6.0, "heat": 0.16, "cold": 0.10, "growth": 0.10, "seed": 1},
    "Нурсая — фидер 10 кВ": {"base": 7.5, "heat": 0.20, "cold": 0.08, "growth": 0.14, "seed": 2},
    "Балыкшы — фидер 10 кВ": {"base": 5.0, "heat": 0.12, "cold": 0.12, "growth": 0.05, "seed": 3},
    "Жулдыз — фидер 10 кВ": {"base": 4.5, "heat": 0.14, "cold": 0.09, "growth": 0.08, "seed": 4},
}

# Трансформаторные подстанции (ТП) внутри районов: у каждой свой профиль и своя модель
TRANSFORMERS = {}
for _i, (_f, _p) in enumerate(FEEDERS.items()):
    _district = _f.split(" — ")[0]
    for _k, (_share, _dh, _dc, _dg) in enumerate([(0.42, 1.15, 0.9, 1.3), (0.33, 0.85, 1.25, 0.8), (0.25, 1.0, 1.0, 1.0)]):
        TRANSFORMERS[f"ТП-{(_i + 1) * 100 + _k + 1} · {_district}"] = {
            "base": round(_p["base"] * _share, 3), "heat": round(_p["heat"] * _share * _dh, 4),
            "cold": round(_p["cold"] * _share * _dc, 4), "growth": round(_p["growth"] * _dg, 3),
            "seed": 1000 + _i * 10 + _k, "district": _district, "feeder": _f, "noise": round(0.12 * _share * 1.3, 4),
        }

# ---------------------------------------------------------------- погода

def synthetic_temperature(idx: pd.DatetimeIndex, seed: int = 0) -> np.ndarray:
    """Климат Атырау: сезон + суточный ход + погодные «волны» (жара, морозы)."""
    rng = np.random.default_rng(100 + seed)
    doy = idx.dayofyear.values
    hour = idx.hour.values
    season = 9.5 - 17.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)      # −8 зимой, +27 летом
    daily_amp = 5 + 3 * np.sin(2 * np.pi * (doy - 80) / 365.25)          # летом суточный размах больше
    daily = daily_amp * np.cos(2 * np.pi * (hour - 15) / 24)            # максимум около 15:00
    # медленные погодные волны (несколько дней)
    n = len(idx)
    walk = np.cumsum(rng.normal(0, 0.35, n))
    walk = walk - pd.Series(walk).rolling(24 * 10, min_periods=1, center=True).mean().values
    return season + daily + 1.6 * walk + rng.normal(0, 0.6, n)


REAL_WEATHER_CSV = __import__("pathlib").Path(__file__).parent / "data" / "atyrau_weather_hourly.csv"


def real_temperature() -> pd.Series | None:
    """Реальная почасовая температура Атырау (Open-Meteo, реанализ ERA5), если файл есть в kit/data/.
    Ищет колонку времени (time/date/datetime), температуры (temperature_2m/temp) и, если есть, колонку места — берёт Атырау."""
    if not REAL_WEATHER_CSV.exists():
        return None
    try:
        df = pd.read_csv(REAL_WEATHER_CSV)
        cols = {c.lower(): c for c in df.columns}
        tcol = next(cols[c] for c in cols if c in ("time", "datetime", "date", "timestamp"))
        vcol = next(cols[c] for c in cols if c.startswith("temperature_2m") or c in ("temp", "temperature", "t2m"))
        loc = next((cols[c] for c in cols if c in ("district", "location", "place", "city", "name", "район", "raion")), None)
        if loc is not None:
            m = df[loc].astype(str).str.lower().str.contains("атырау|atyrau")
            df = df[m] if m.any() else df[df[loc] == df[loc].iloc[0]]
        s = pd.Series(df[vcol].astype(float).values, index=pd.to_datetime(df[tcol]).dt.tz_localize(None) if pd.to_datetime(df[tcol]).dt.tz is not None else pd.to_datetime(df[tcol]))
        return s[~s.index.duplicated()].sort_index()
    except Exception:
        return None


def fetch_weather_forecast(hours: int = 48) -> pd.DataFrame | None:
    """Реальный почасовой прогноз температуры для Атырау. None — если нет интернета."""
    url = (
        "https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
        "&hourly=temperature_2m&forecast_days=3&timezone=Asia%%2FAqtobe" % ATYRAU
    )
    try:
        with urllib.request.urlopen(url, timeout=6) as r:
            j = json.loads(r.read())
        df = pd.DataFrame({"time": pd.to_datetime(j["hourly"]["time"]), "temp": j["hourly"]["temperature_2m"]})
        now = pd.Timestamp.now(tz="Asia/Aqtobe").tz_localize(None).floor("h")
        return df[df.time > now].head(hours).reset_index(drop=True)
    except Exception:
        return None

# ---------------------------------------------------------------- нагрузка

SERIES_END = "2027-01-01"  # ряд всегда генерируется до этой даты и обрезается — цифры не меняются в течение дня


def synthetic_load(feeder: str, start="2025-01-01", end="2026-12-15") -> pd.DataFrame:
    full = _synthetic_full(feeder, start)
    return full[full.time < pd.Timestamp(end)].reset_index(drop=True)


def _synthetic_full(feeder: str, start: str) -> pd.DataFrame:
    p = FEEDERS[feeder] if feeder in FEEDERS else TRANSFORMERS[feeder]
    rng = np.random.default_rng(p["seed"])
    idx = pd.date_range(start, SERIES_END, freq="h", inclusive="left")
    t = synthetic_temperature(idx, p["seed"])
    real = real_temperature()
    if real is not None:  # реальная погода Атырау там, где она есть; дальше — синтетика
        r = real.reindex(idx)
        t = np.where(r.notna().values, r.values, t)
    h = idx.hour.values
    dow = idx.dayofweek.values
    # суточный профиль: утро 8–9, вечер 19–22, ночью минимум
    prof = 0.75 + 0.18 * np.exp(-((h - 8.5) ** 2) / 4) + 0.38 * np.exp(-((h - 20.5) ** 2) / 5) - 0.12 * np.exp(-((h - 4) ** 2) / 6)
    weekend = np.where(dow >= 5, 0.93, 1.0)
    cooling = p["heat"] * np.clip(t - 24, 0, None) ** 1.25          # кондиционеры
    heating = p["cold"] * np.clip(2 - t, 0, None)                    # обогреватели
    years = (idx - idx[0]).days.values / 365.25
    growth = 1 + p["growth"] * years                                  # новые ЖК
    noise = rng.normal(0, p.get("noise", 0.12), len(idx))
    load = p["base"] * prof * weekend * growth + (cooling + heating) * prof + noise
    # редкие события: самовольные подключения / аварийные переключения (+10–25% на несколько часов)
    for s in rng.choice(len(idx) - 6, size=int(len(idx) / 2500), replace=False):
        load[s : s + rng.integers(2, 6)] *= rng.uniform(1.1, 1.25)
    return pd.DataFrame({"time": idx, "load_mw": np.round(load, 3), "temp": np.round(t, 1)})


TEST_START = "2026-06-01"  # всё, что раньше, — обучение и настройка; всё, что позже, — только проверка


def default_threshold(df: pd.DataFrame, test_start: str | None = TEST_START) -> float:
    """Порог по умолчанию: 99-й перцентиль нагрузки за последние 365 дней ДО начала проверочного периода
    (≈ допустимая нагрузка фидера). Проверочные данные в расчёт порога не попадают."""
    d = df[df.time < pd.Timestamp(test_start)] if test_start is not None else df
    if len(d) < 24 * 30:  # загруженные данные: берём первые 75% как обучение
        d = df.iloc[: int(len(df) * 0.75)]
    return float(np.round(d.load_mw.tail(24 * 365).quantile(0.99), 2))

# ---------------------------------------------------------------- признаки и модель

MAX_H = 24
LEVEL_H = 24 * 14


def _level(load: np.ndarray, origin: np.ndarray) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(load))])
    o = np.asarray(origin)
    return (c[o + 1] - c[o + 1 - LEVEL_H]) / LEVEL_H


def _features(load: np.ndarray, temp: np.ndarray, times: pd.DatetimeIndex, origin: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Признаки для прогноза нагрузки в момент origin+h по данным, известным в момент origin."""
    tgt = origin + h
    tt = times[tgt]
    lag24 = np.where(h <= 24, load[tgt - 24], np.nan)
    return np.column_stack([
        h,
        tt.hour, tt.dayofweek, tt.month,
        temp[tgt],                       # прогноз погоды на целевой час
        load[origin],                    # последнее известное значение
        lag24,                           # тот же час вчера
        load[tgt - 168],                 # тот же час неделю назад
        load[origin - 23 : origin + 1].mean() if np.isscalar(origin) else np.array([load[o - 23 : o + 1].mean() for o in origin]),
        temp[origin],
    ])


def _norm(X: np.ndarray, lvl: np.ndarray) -> np.ndarray:
    """Нагрузочные признаки (столбцы 5–8) делим на уровень последних 14 дней."""
    X = X.copy()
    X[:, 5:9] = X[:, 5:9] / lvl[:, None]
    return X


class PeakForecaster:
    def __init__(self, max_iter: int = 400):
        self.model = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        self.sigma = None  # ошибка по горизонтам
        self.clf = None    # отдельный классификатор «будет ли превышение порога»
        self.threshold = None

    def fit(self, df: pd.DataFrame, train_end: int, seed: int = 0, threshold: float | None = None):
        rng = np.random.default_rng(seed)
        load, temp, times = df.load_mw.values, df.temp.values, pd.DatetimeIndex(df.time)
        origins = np.arange(LEVEL_H, train_end - MAX_H)
        h = rng.integers(1, MAX_H + 1, len(origins))
        lvl = _level(load, origins)
        X = _norm(_features(load, temp, times, origins, h), lvl)
        y_abs = load[origins + h]
        y = y_abs / lvl
        # последние 30 дней обучения (на коротких данных — последняя четверть) — для оценки неопределённости
        cut = len(origins) - min(24 * 30, len(origins) // 4)
        self.model.fit(X[:cut], y[:cut])
        res = y_abs[cut:] - self.model.predict(X[cut:]) * lvl[cut:]
        self.sigma = np.array([res[h[cut:] == k].std() if (h[cut:] == k).sum() > 5 else res.std() for k in range(1, MAX_H + 1)])
        self.model.fit(X, y)
        if threshold is not None and (y_abs > threshold).sum() >= 20:
            self.threshold = threshold
            pred = self.model.predict(X) * lvl
            Xc = np.column_stack([X, pred / threshold, (pred - threshold) / threshold])
            self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight="balanced", random_state=0)
            self.clf.fit(Xc, (y_abs > threshold).astype(int))
        return self

    def prob(self, X: np.ndarray, pred: np.ndarray, h: np.ndarray, threshold: float) -> np.ndarray:
        """Вероятность превышения: классификатор (если обучен на этом пороге), иначе из распределения ошибки."""
        p_norm = 1 - norm.cdf((threshold - pred) / self.sigma[h - 1])
        if self.clf is not None and self.threshold == threshold:
            p_clf = self.clf.predict_proba(np.column_stack([X, pred / threshold, (pred - threshold) / threshold]))[:, 1]
            return 0.5 * p_clf + 0.5 * p_norm
        return p_norm

    def predict(self, df: pd.DataFrame, origin: int, hours: int, threshold: float, temp_future: np.ndarray | None = None) -> pd.DataFrame:
        """Прогноз на hours часов вперёд от индекса origin. temp_future — реальный прогноз погоды, если есть."""
        load = df.load_mw.values.copy()
        temp = df.temp.values.copy()
        times = pd.DatetimeIndex(df.time)
        n_extra = max(0, origin + hours + 1 - len(df))
        if n_extra:
            times = times.append(pd.date_range(times[-1] + pd.Timedelta(hours=1), periods=n_extra, freq="h"))
            temp = np.concatenate([temp, synthetic_temperature(times[-n_extra:])])
            load = np.concatenate([load, np.full(n_extra, np.nan)])
        if temp_future is not None:
            k = min(hours, len(temp_future))
            temp[origin + 1 : origin + 1 + k] = temp_future[:k]
        h = np.arange(1, hours + 1)
        o = np.full(hours, origin)
        lvl = _level(load, o)
        X = _norm(_features(load, temp, times, o, h), lvl)
        pred = self.model.predict(X) * lvl
        sig = self.sigma[h - 1]
        return pd.DataFrame({
            "time": times[origin + h],
            "forecast": pred,
            "low": pred - 1.28 * sig,
            "high": pred + 1.28 * sig,
            "p_exceed": self.prob(X, pred, h, threshold),
            "temp": temp[origin + h],
        })

# ---------------------------------------------------------------- проверка (то, что просят на защите)

def _events(mask: np.ndarray, gap: int = 2) -> list[tuple[int, int]]:
    """Подряд идущие часы True; события с разрывом ≤ gap часов объединяются в одно."""
    raw = _raw_events(mask)
    out = []
    for e in raw:
        if out and e[0] - out[-1][1] - 1 <= gap:
            out[-1] = (out[-1][0], e[1])
        else:
            out.append(e)
    return out


def _raw_events(mask: np.ndarray) -> list[tuple[int, int]]:
    ev, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            ev.append((start, i - 1)); start = None
    if start is not None:
        ev.append((start, len(mask) - 1))
    return ev


BT_END = "2026-12-15"  # проверка всегда до этой даты — одинаковые цифры весь день


def backtest(model: PeakForecaster, df: pd.DataFrame, test_start: int, threshold: float, lead: int = 3, p_alert: float = 0.5, tol: int = 1, end: str | None = BT_END) -> dict:
    """Предупреждение за `lead` часов: для каждого часа теста берём прогноз, сделанный за lead часов до него.
    Считаем на уровне СОБЫТИЙ: пик = подряд идущие часы выше порога."""
    if end is not None and df.time.iloc[-1] >= pd.Timestamp(end):
        df = df[df.time < pd.Timestamp(end)]
    load, temp, times = df.load_mw.values, df.temp.values, pd.DatetimeIndex(df.time)
    tgt = np.arange(test_start, len(df))
    origins = tgt - lead
    lvl = _level(load, origins)
    X = _norm(_features(load, temp, times, origins, np.full(len(tgt), lead)), lvl)
    pred = model.model.predict(X) * lvl
    p = model.prob(X, pred, np.full(len(tgt), lead), threshold)
    actual = load[tgt] > threshold
    alert = p >= p_alert
    # базовая линия «как вчера в этот час»
    naive_alert = load[tgt - 24] > threshold

    def score(al):
        peaks, alerts = _events(actual), _events(al)
        def near(a, b):
            return a[0] - tol <= b[1] and b[0] - tol <= a[1]
        detected = sum(any(near(pk, a) for a in alerts) for pk in peaks)
        false = sum(not any(near(a, pk) for pk in peaks) for a in alerts)
        return {"пиков всего": len(peaks), "обнаружено": detected, "пропущено": len(peaks) - detected,
                "ложных тревог": false, "доля обнаруженных": detected / len(peaks) if peaks else float("nan")}

    return {
        "model": score(alert),
        "naive": score(naive_alert),
        "mae": float(np.mean(np.abs(pred - load[tgt]))),
        "mae_naive": float(np.mean(np.abs(load[tgt - 24] - load[tgt]))),
        "frame": pd.DataFrame({"time": times[tgt], "actual": load[tgt], "forecast": pred, "p_exceed": p, "alert": alert, "peak": actual}),
    }

# ---------------------------------------------------------------- сообщение диспетчеру

def alert_text(feeder: str, fc: pd.DataFrame, threshold: float, p_alert: float, ref_time=None) -> tuple[str, str, str]:
    """Возвращает (уровень, текст на русском, текст на казахском). Без интернета — шаблон."""
    risky = fc[fc.p_exceed >= p_alert]
    peak = fc.loc[fc.forecast.idxmax()]
    if risky.empty:
        near = fc.p_exceed.max() >= 0.25 or peak.forecast >= 0.95 * threshold
        if near:
            lvl = "внимание"
            ru = (f"{feeder}: нагрузка приближается к порогу {threshold:.2f} МВт — пик {peak.forecast:.2f} МВт "
                  f"({peak.forecast / threshold:.0%} порога) около {peak.time:%H:%M}, вероятность превышения {fc.p_exceed.max():.0%}. "
                  f"Рекомендация: держать участок на контроле, проверить резерв соседнего фидера.")
            kz = (f"{feeder}: жүктеме {threshold:.2f} МВт шегіне жақындап келеді — {peak.time:%H:%M} шамасында {peak.forecast:.2f} МВт "
                  f"(шектің {peak.forecast / threshold:.0%}), асу ықтималдығы {fc.p_exceed.max():.0%}. Ұсыныс: учаскені бақылауда ұстау.")
            return lvl, ru, kz
        lvl = "норма"
        ru = f"{feeder}: превышения порога {threshold:.2f} МВт в ближайшие {len(fc)} ч не ожидается. Максимум {peak.forecast:.2f} МВт в {peak.time:%H:%M}."
        kz = f"{feeder}: алдағы {len(fc)} сағатта {threshold:.2f} МВт шегінен асу күтілмейді. Ең жоғары жүктеме {peak.time:%H:%M}-де {peak.forecast:.2f} МВт."
        return lvl, ru, kz
    first = risky.iloc[0]
    over = fc[fc.forecast > threshold]
    shed = float((over.forecast - threshold).max()) if len(over) else 0.0
    win = f"{over.time.min():%H:%M}–{(over.time.max() + pd.Timedelta(hours=1)):%H:%M}" if len(over) else f"{first.time:%H:%M}"
    # часы до риска считаем от момента прогноза (ref_time), а не от начала показанного окна
    hrs_to = (int((first.time - pd.Timestamp(ref_time)).total_seconds() // 3600) if ref_time is not None
              else int((first.time - fc.time.iloc[0]).total_seconds() // 3600) + 1)
    lvl = "тревога"
    cause = "жара и кондиционеры" if first.temp >= 28 else ("мороз и обогреватели" if first.temp <= 0 else "вечерний пик потребления")
    ru = (f"{feeder}: через ~{hrs_to} ч ({first.time:%H:%M}) вероятность превышения порога {threshold:.2f} МВт — {first.p_exceed:.0%}. "
          f"Пик {peak.forecast:.2f} МВт ({peak.forecast / threshold:.0%} порога) около {peak.time:%H:%M}; прогноз температуры на час риска {first.temp:.0f} °C, вероятная причина: {cause}. "
          f"Рекомендация: снять или перевести на соседний фидер ≈{max(shed, 0.05):.2f} МВт в {win}, предупредить дежурную бригаду.")
    kz = (f"{feeder}: шамамен {hrs_to} сағаттан кейін ({first.time:%H:%M}) {threshold:.2f} МВт шегінен асу ықтималдығы — {first.p_exceed:.0%}. "
          f"Ең жоғары жүктеме {peak.forecast:.2f} МВт, {peak.time:%H:%M} шамасында; қауіпті сағаттағы болжамды температура {first.temp:.0f} °C. "
          f"Ұсыныс: {win} аралығында ≈{max(shed, 0.05):.2f} МВт жүктемені азайту немесе көрші фидерге ауыстыру, кезекші бригаданы ескерту.")
    return lvl, ru, kz


FEATURE_NAMES = ["Горизонт прогноза", "Час суток", "День недели", "Месяц", "Температура в целевой час",
                 "Нагрузка сейчас", "Нагрузка вчера в этот час", "Нагрузка неделю назад", "Средняя нагрузка за сутки",
                 "Температура сейчас"]


def feature_importance(model: PeakForecaster, df: pd.DataFrame, test_start: int, n: int = 3000, seed: int = 0) -> pd.Series:
    """Что сильнее всего влияет на прогноз: насколько растёт ошибка, если перемешать признак (permutation importance)."""
    rng = np.random.default_rng(seed)
    load, temp, times = df.load_mw.values, df.temp.values, pd.DatetimeIndex(df.time)
    hi = len(df) - MAX_H - 1
    origins = rng.integers(max(LEVEL_H, test_start), hi, n) if hi > max(LEVEL_H, test_start) + 10 else rng.integers(LEVEL_H, hi, n)
    h = rng.integers(1, MAX_H + 1, n)
    lvl = _level(load, origins)
    X = _norm(_features(load, temp, times, origins, h), lvl)
    y = load[origins + h]
    base = np.mean(np.abs(model.model.predict(X) * lvl - y))
    imp = {}
    for j, name in enumerate(FEATURE_NAMES):
        Xp = X.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp[name] = np.mean(np.abs(model.model.predict(Xp) * lvl - y)) - base
    s_ = pd.Series(imp).clip(lower=0)
    return (s_ / s_.sum()).sort_values()


def peak_hours_error(frame: pd.DataFrame, top: float = 0.1) -> tuple[float, float]:
    """Средняя ошибка (МВт) в 10% самых нагруженных часов: модель и «как вчера» не считаем здесь — только модель."""
    q = frame.actual.quantile(1 - top)
    f = frame[frame.actual >= q]
    return float(np.mean(np.abs(f.forecast - f.actual))), float(len(f))
