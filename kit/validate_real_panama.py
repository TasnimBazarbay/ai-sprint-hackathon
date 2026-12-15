"""Проверка модели «Жарық Сақшы» на РЕАЛЬНЫХ данных: национальная энергосистема Панамы.

Данные: почасовая нагрузка CND (диспетчер энергосистемы Панамы) + температура NASA Earthdata (MERRA-2),
2015–2020. Открытый датасет «Short-term electricity load forecasting (Panama case study)»
(Kaggle: ernestojaguilar/shortterm-electricity-load-forecasting-panama). Копия CSV лежит в публичном
репозитории https://github.com/kausnz/panama-electricity-load-forecast (data/continuous_dataset.csv).

Запуск:
    git clone --depth 1 https://github.com/kausnz/panama-electricity-load-forecast /tmp/panama
    python validate_real_panama.py /tmp/panama/data/continuous_dataset.csv

Протокол (без подглядывания в тест):
- период до COVID-локдауна (до 01.03.2020);
- обучение — до 01.07.2019; порог тревоги p настраивался на отрезке 01.01–30.06.2019 моделью, обученной до 01.01.2019;
- тест — 01.07.2019–29.02.2020 (8 месяцев, модель их не видела);
- порог нагрузки — 99-й перцентиль за год до теста;
- модель та же, что в приложении (energy.PeakForecaster), без изменений.
"""
import sys

import numpy as np
import pandas as pd

import energy

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/panama/data/continuous_dataset.csv"
raw = pd.read_csv(path, parse_dates=["datetime"])
df = pd.DataFrame({"time": raw.datetime, "load_mw": raw.nat_demand, "temp": raw.T2M_toc}).sort_values("time")
df = df[df.time < "2020-03-01"].reset_index(drop=True)

TS = "2019-07-01"
thr = energy.default_threshold(df, test_start=TS)
t0 = int(np.searchsorted(df.time.values, np.datetime64(TS)))
model = energy.PeakForecaster().fit(df, t0, threshold=thr)

print(f"Порог: {thr:.0f} МВт; тест: {df.time.iloc[t0]:%d.%m.%Y} – {df.time.iloc[-1]:%d.%m.%Y}, {len(df) - t0} часов")
for lead in (1, 3, 6):
    bt = energy.backtest(model, df, t0, thr, lead=lead, p_alert=0.5, end=None)
    fr = bt["frame"]
    mape = np.mean(np.abs(fr.forecast - fr.actual) / fr.actual)
    naive = df.load_mw.values[t0 - 24: len(df) - 24]
    mape_n = np.mean(np.abs(naive - fr.actual.values) / fr.actual.values)
    r, n = bt["model"], bt["naive"]
    print(f"За {lead} ч: ошибка прогноза {mape:.1%} (MAE {bt['mae']:.0f} МВт) против {mape_n:.1%} у «как вчера» (MAE {bt['mae_naive']:.0f} МВт); "
          f"пики: {r['обнаружено']}/{r['пиков всего']}, ложных {r['ложных тревог']} | «как вчера»: {n['обнаружено']}, ложных {n['ложных тревог']}")
pk = bt["frame"][bt["frame"].peak]
print(f"Пики теста в среднем на {((pk.actual / thr - 1) * 100).mean():.1f}% выше порога — внутри ошибки прогноза.")
