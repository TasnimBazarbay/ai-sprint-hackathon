"""Жарық Сақшы — AI-прогноз пиковой нагрузки на электросеть Атырау.
Запуск: streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import energy

# Секреты Streamlit Cloud -> переменные окружения
try:
    for k in ("TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass


def send_telegram(text: str) -> str:
    import json
    import urllib.parse
    import urllib.error
    import urllib.request
    def secret(*names):  # переменная окружения или секрет Streamlit Cloud (Settings → Secrets)
        for n in names:
            v = os.getenv(n)
            if not v:
                try:
                    v = st.secrets.get(n)
                except Exception:
                    v = None
            if v:
                return str(v).strip()
        return None
    tok = secret("TELEGRAM_TOKEN", "BOT_TOKEN")
    chat = secret("TELEGRAM_CHAT_ID", "CHAT_ID") or "@zharyk_saqshy_atyrau"
    if not tok:
        return "Telegram не настроен: задайте TELEGRAM_TOKEN (переменная окружения или Secrets в Streamlit Cloud)."
    try:
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        with urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data=data, timeout=10) as r:
            return f"Отправлено в Telegram ({chat}) ✅" if json.loads(r.read()).get("ok") else "Telegram вернул ошибку"
    except urllib.error.HTTPError as e:
        try:
            desc = json.loads(e.read()).get("description", "")
        except Exception:
            desc = ""
        hint = {401: "токен неверный — перевыпустите его в @BotFather", 400: "канал не найден — проверьте TELEGRAM_CHAT_ID",
                403: "бот не администратор канала"}.get(e.code, "")
        return f"Telegram отклонил сообщение ({e.code} {desc}). {hint}".strip()
    except Exception as e:
        return f"Не удалось отправить: {e}"

st.set_page_config(page_title="Жарық Сақшы — прогноз пиков", page_icon="⚡", layout="wide")

TEST_START = np.datetime64(energy.TEST_START)


@st.cache_data(show_spinner=False)
def load_data(feeder: str, now_key: str) -> pd.DataFrame:
    """now_key = 'ГГГГ-ММ-ДД ЧЧ' — данные до текущего часа включительно (кэш обновляется каждый час)."""
    end = pd.Timestamp(now_key + ":00") + pd.Timedelta(hours=1)
    return energy.synthetic_load(feeder, end=end)


@st.cache_resource(show_spinner=False)
def get_model(feeder: str, today: str, threshold: float):
    df = load_data(feeder, today + " 00")
    ts = int(np.searchsorted(df.time.values, TEST_START))
    return energy.PeakForecaster().fit(df, ts, threshold=threshold), ts


@st.cache_resource(show_spinner=False)
def get_tp_model(name: str, today: str):
    d = load_data(name, today + " 00")
    th = energy.default_threshold(d)
    ts = int(np.searchsorted(d.time.values, TEST_START))
    return energy.PeakForecaster(max_iter=200).fit(d, ts, threshold=th), ts, th


STATUS_COLOR = {"норма": "#16a34a", "внимание": "#f59e0b", "тревога": "#dc2626"}
STATUS_ICON = {"норма": "🟢", "внимание": "🟠", "тревога": "🔴"}


def tile(title: str, level: str, pct: float, prob: float, when: str, sub: str = "") -> str:
    c = STATUS_COLOR[level]
    return (f'<div style="border:1px solid #33415555;border-left:6px solid {c};border-radius:12px;padding:12px 14px;margin-bottom:10px;'
            f'background:#0f172a08">'
            f'<div style="font-weight:700;font-size:15px">{title}</div>'
            f'<div style="font-size:13px;opacity:.75">{sub}</div>'
            f'<div style="font-size:28px;font-weight:800;color:{c};line-height:1.2">{pct:.0%}</div>'
            f'<div style="font-size:13px">{STATUS_ICON[level]} {level} · вероятность {prob:.0%}</div>'
            f'<div style="font-size:13px;opacity:.75">первый риск: {when}</div></div>')


@st.cache_data(show_spinner=False, ttl=1800)
def weather():
    return energy.fetch_weather_forecast(48)


today = str(pd.Timestamp.now(tz="Asia/Aqtobe").date())
now_key = pd.Timestamp.now(tz="Asia/Aqtobe").strftime("%Y-%m-%d %H")

# ---------------- боковая панель
st.sidebar.title("⚡ Жарық Сақшы")
st.sidebar.caption("Свет под защитой: предупреждаем энергетиков о перегрузке заранее")
up = st.sidebar.file_uploader("Свои данные (CSV: time, load_mw, temp)", type="csv",
                              help="Почасовые данные участка: время, нагрузка в МВт, температура. Минимум 60 дней.")
if up is not None:
    feeder = "Загруженные данные"
    try:
        raw = pd.read_csv(up)
    except Exception as e:
        st.error(f"Не удалось прочитать CSV: {e}"); st.stop()
    miss = [c for c in ("time", "load_mw", "temp") if c not in raw.columns]
    if miss:
        st.error(f"В CSV нет столбцов: {', '.join(miss)}. Нужны: time, load_mw, temp."); st.stop()
    raw["time"] = pd.to_datetime(raw["time"], errors="coerce")
    raw[["load_mw", "temp"]] = raw[["load_mw", "temp"]].apply(pd.to_numeric, errors="coerce")
    bad = int(raw[["time", "load_mw", "temp"]].isna().any(axis=1).sum())
    df_f = (raw.dropna(subset=["time", "load_mw", "temp"]).drop_duplicates("time").sort_values("time")
            .reset_index(drop=True)[["time", "load_mw", "temp"]])
    if bad:
        st.sidebar.warning(f"Пропущено строк с пустыми или неверными значениями: {bad}.")
    if len(df_f) < 24 * 60:
        st.error(f"Мало данных: {len(df_f) / 24:.0f} дн. Нужно минимум 60 дней почасовых записей."); st.stop()
    TEST_START = df_f.time.values[int(len(df_f) * 0.75)]
else:
    feeder = st.sidebar.selectbox("Участок сети", list(energy.FEEDERS))
    df_f = load_data(feeder, now_key)
thr = st.sidebar.number_input("Порог нагрузки, МВт", value=energy.default_threshold(df_f, TEST_START if up is not None else energy.TEST_START),
                              min_value=0.1, step=0.1,
                              help="По умолчанию — 99-й перцентиль нагрузки за год (условная допустимая нагрузка фидера)")
p_alert = st.sidebar.slider("Тревога, если вероятность превышения ≥", 0.1, 0.9, 0.5, 0.05)
horizon = st.sidebar.slider("Горизонт прогноза, часов", 6, 24, 24)
mode = st.sidebar.radio("Момент прогноза", ["Сейчас (реальная погода)", "День из истории"])
temp_shift = st.sidebar.slider("Сценарий «что если»: изменить температуру, °C", -15, 15, 0,
                               help="Например +8 °C — аномальная жара, −12 °C — резкое похолодание")
if up is not None:
    st.sidebar.info("Сейчас используются **ваши данные** из CSV. Карта и ситуационный центр остаются демонстрационными (синтетика).")
else:
    st.sidebar.warning("Данные о нагрузке — **синтетические** (смоделированы по климату и структуре потребления Атырау). Погода «Сейчас» — реальная, Open-Meteo, если доступна.")

@st.cache_resource(show_spinner=False)
def get_model_uploaded(data: pd.DataFrame, threshold: float, test_start_ts):
    ts = int(np.searchsorted(data.time.values, test_start_ts))
    return energy.PeakForecaster().fit(data, ts, threshold=threshold), ts


with st.spinner("Обучаю модель на истории участка…"):
    if up is not None:
        model, test_start = get_model_uploaded(df_f, round(thr, 2), TEST_START)
    else:
        model, test_start = get_model(feeder, today, round(thr, 2))

# ---------------- момент прогноза
if mode.startswith("Сейчас"):
    origin = len(df_f) - 1
    w = weather()
    temp_future = w.temp.values if w is not None else None
    weather_note = "реальный прогноз Open-Meteo" if w is not None else "нет интернета — синтетический прогноз погоды"
else:
    lo, hi = pd.Timestamp(TEST_START) + pd.Timedelta(days=1), df_f.time.iloc[-1] - pd.Timedelta(days=2)
    day = st.sidebar.date_input("Дата", value=min(max(pd.Timestamp("2026-06-10"), lo), hi), min_value=lo, max_value=hi)
    hour = st.sidebar.slider("Час прогноза", 0, 23, 14)
    origin = int(np.searchsorted(df_f.time.values, np.datetime64(pd.Timestamp(day) + pd.Timedelta(hours=hour))))
    temp_future = None
    weather_note = "погода из истории (синтетика)"

if temp_shift:
    base_t = temp_future if temp_future is not None else df_f.temp.values[origin + 1: origin + 1 + horizon]
    if len(base_t) < horizon:
        base_t = np.concatenate([base_t, energy.synthetic_temperature(pd.date_range(df_f.time.iloc[-1], periods=horizon - len(base_t) + 1, freq="h")[1:])])
    temp_future = np.asarray(base_t, dtype=float) + temp_shift

fc = model.predict(df_f, origin, horizon, thr, temp_future)
level, txt_ru, txt_kz = energy.alert_text(feeder, fc, thr, p_alert)

# ---------------- шапка
st.title("Жарық Сақшы — AI-прогноз пиковой нагрузки")
st.caption(f"Атырау · {feeder} · прогноз от {df_f.time.iloc[origin]:%d.%m.%Y %H:%M} на {horizon} ч · погода: {weather_note}"
           + (f" · сценарий {temp_shift:+d} °C" if temp_shift else ""))

color = {"норма": "🟢", "внимание": "🟠", "тревога": "🔴"}[level]
peak = fc.loc[fc.forecast.idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Статус", f"{color} {level}")
c2.metric("Пик прогноза", f"{peak.forecast:.2f} МВт", f"{peak.forecast / thr:.0%} от порога", delta_color="off")
c3.metric("Время пика", f"{peak.time:%H:%M}")
c4.metric("Макс. вероятность превышения", f"{fc.p_exceed.max():.0%}")

box = st.error if level == "тревога" else (st.warning if level == "внимание" else st.success)
box(f"**Диспетчеру:** {txt_ru}\n\n**Диспетчерге:** {txt_kz}")
if st.button("📨 Отправить предупреждение в Telegram дежурной смене", disabled=not mode.startswith("Сейчас"),
             help="Только для прогноза «Сейчас»: исторический день — это демонстрация, по нему уведомления не отправляются."):
    st.info(send_telegram(f"{color} {level.upper()}\n\n{txt_ru}\n\n{txt_kz}"))

# ---------------- график
hist = df_f.iloc[max(0, origin - 72): origin + 1]
fact = df_f.iloc[origin + 1: origin + 1 + horizon] if origin + horizon < len(df_f) else None
fig = go.Figure()
fig.add_trace(go.Scatter(x=fc.time, y=fc.high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=fc.time, y=fc.low, mode="lines", fill="tonexty", fillcolor="rgba(59,130,246,0.18)", line=dict(width=0), name="80% интервал"))
fig.add_trace(go.Scatter(x=hist.time, y=hist.load_mw, name="Факт (история)", line=dict(color="#334155", width=2)))
fig.add_trace(go.Scatter(x=fc.time, y=fc.forecast, name="Прогноз", mode="lines", line=dict(color="#2563eb", width=3)))
if fact is not None and mode.startswith("День") and not temp_shift:
    fig.add_trace(go.Scatter(x=fact.time, y=fact.load_mw, name="Что было на самом деле", line=dict(color="#16a34a", width=2, dash="dot")))
risk = fc[fc.p_exceed >= p_alert]
if not risk.empty:
    fig.add_trace(go.Scatter(x=risk.time, y=risk.forecast, mode="markers", name="Риск превышения",
                             marker=dict(color="#dc2626", size=10, symbol="triangle-up")))
fig.add_hline(y=thr, line_dash="dash", line_color="#dc2626", annotation_text=f"Порог {thr:.2f} МВт")
fig.add_vline(x=df_f.time.iloc[origin], line_dash="dot", line_color="#94a3b8")
fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="МВт", legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, key="main_chart")

with st.expander("📋 Прогноз по часам и скачивание"):
    tbl = fc[["time", "forecast", "low", "high", "p_exceed", "temp"]].copy()
    if fact is not None and not temp_shift:
        tbl = tbl.merge(fact[["time", "load_mw"]].rename(columns={"load_mw": "fact"}), on="time", how="left")
    tbl = tbl.rename(columns={"time": "Время", "forecast": "Прогноз, МВт", "low": "Нижняя граница", "high": "Верхняя граница",
                              "p_exceed": "Вероятность превышения", "temp": "Температура, °C", "fact": "Факт, МВт"})
    tbl["Вероятность превышения"] = (tbl["Вероятность превышения"] * 100).round(0).astype(int).astype(str) + "%"
    st.dataframe(tbl.round(3), hide_index=True)
    st.download_button("⬇️ Скачать прогноз (CSV)", tbl.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"prognoz_{feeder.split(' ')[0]}_{df_f.time.iloc[origin]:%Y%m%d_%H}{f'_temp{temp_shift:+d}C' if temp_shift else ''}.csv", mime="text/csv")

tab0, tab1, tab2, tab4, tab3 = st.tabs(["🌍 Карта города", "🗺️ Ситуационный центр", "✅ Проверка на истории", "🔎 Почему такой прогноз", "ℹ️ Как это работает"])

# ---------------- 3D-карта (фронтенд из map/template.html + живые прогнозы модели)
with tab0:
    @st.cache_data(show_spinner=False, ttl=3600)
    def map_html(hour_key: str, version: str) -> str:
        """version — хэш template.html и export_map_json.py: при их изменении кэш сбрасывается."""
        import json as _json
        from pathlib import Path as _P
        import export_map_json
        data = export_map_json.build()
        payload = _json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        tpl = (_P(__file__).resolve().parent.parent / "map" / "template.html").read_text(encoding="utf-8")
        return tpl.replace("/*__MAPDATA__*/null", payload, 1)

    if not mode.startswith("Сейчас") or temp_shift or up is not None:
        st.info("Карта всегда показывает реальное время: «Сейчас», «+6 ч», «Завтра» и свои сценарии «что если». "
                "Выбранный в панели слева день из истории, сдвиг температуры и загруженный CSV на карту не влияют.")
    try:
        with st.spinner("Готовлю карту: прогнозы модели по всем районам и сценариям…"):
            import hashlib
            from pathlib import Path as _P2
            _root = _P2(__file__).resolve().parent
            _ver = hashlib.md5(((_root.parent / "map" / "template.html").read_bytes() + (_root / "export_map_json.py").read_bytes())).hexdigest()
            html = map_html(pd.Timestamp.now(tz="Asia/Aqtobe").strftime("%Y-%m-%d %H"), _ver)
        if hasattr(st, "iframe"):
            st.iframe(html, height=820)
        else:  # старые версии Streamlit
            import streamlit.components.v1 as components
            components.html(html, height=820, scrolling=False)
        st.caption("Цвет района — риск перегрузки по прогнозу ML-модели: зелёный — норма, жёлтый — нагрузка близка к допустимой, красный — вероятно превышение. «Риск, %» — вероятность превышения допустимой нагрузки, а не вероятность аварии. Сценарий «Авария на подстанции» означает, что участок временно может держать на 20% меньше. Прогнозы обновляются раз в час; координаты районов примерные.")
    except Exception as e:
        st.warning(f"Карта не загрузилась: {e}. Остальные вкладки работают.")

# ---------------- ситуационный центр
with tab1:
    if up is not None:
        st.info("Для загруженных данных ситуационный центр не строится.")
    else:
        st.markdown("**Районы (фидеры 10 кВ)** — пик прогноза в % от допустимой нагрузки")
        cols = st.columns(4)
        same_origin = lambda d: len(d) - 1 if mode.startswith("Сейчас") else int(np.searchsorted(d.time.values, df_f.time.values[origin]))
        for i, f in enumerate(energy.FEEDERS):
            d = load_data(f, now_key)
            th = energy.default_threshold(d)
            m, _ = get_model(f, today, round(th, 2))
            r = m.predict(d, same_origin(d), horizon, th, temp_future)
            lv, _, _ = energy.alert_text(f, r, th, p_alert)
            first = r[r.p_exceed >= p_alert]
            cols[i].markdown(tile(f.split(" — ")[0], lv, r.forecast.max() / th, r.p_exceed.max(),
                                  first.time.iloc[0].strftime("%H:%M") if len(first) else "—", "фидер 10 кВ"), unsafe_allow_html=True)

        st.markdown("**Трансформаторные подстанции (ТП)** — у каждой своя модель ИИ")
        show_tp = st.toggle("Показать прогноз по 12 трансформаторам", value=True,
                            help="Первый запуск обучает 12 моделей (≈30 с), дальше — мгновенно.")
        if show_tp:
            with st.spinner("Прогноз по каждой ТП…"):
                tp_rows = []
                for name, p in energy.TRANSFORMERS.items():
                    m, ts_, th = get_tp_model(name, today)
                    d = load_data(name, now_key)
                    r = m.predict(d, same_origin(d), horizon, th, temp_future)
                    lv, ru, _ = energy.alert_text(name, r, th, p_alert)
                    first = r[r.p_exceed >= p_alert]
                    tp_rows.append((name, p["district"], lv, r, th, first, ru))
            for district in [f.split(" — ")[0] for f in energy.FEEDERS]:
                items = [x for x in tp_rows if x[1] == district]
                cc = st.columns(len(items))
                for j, (name, _, lv, r, th, first, _) in enumerate(items):
                    cc[j].markdown(tile(name.split(" · ")[0], lv, r.forecast.max() / th, r.p_exceed.max(),
                                        first.time.iloc[0].strftime("%H:%M") if len(first) else "—", district), unsafe_allow_html=True)
            n_alarm = sum(1 for x in tp_rows if x[2] == "тревога")
            st.caption(f"Тревога на {n_alarm} из {len(tp_rows)} ТП. Диспетчер видит, какой именно трансформатор перегрузится, а не только район. "
                       "Нагрузка ТП — синтетические данные; на проверке (июнь–декабрь) модели ТП ловят 85% перегрузок против 66% у метода «как вчера».")
        st.caption("Все участки на одном экране — для ситуационного центра акимата и диспетчерской «Атырау Жарык».")

# ---------------- проверка
with tab2:
    lead = st.select_slider("Предупреждение за, часов", [1, 2, 3, 6, 12], value=3)
    bt = energy.backtest(model, df_f, test_start, thr, lead=lead, p_alert=p_alert)
    mdl, nv = bt["model"], bt["naive"]
    gain = 1 - bt["mae"] / bt["mae_naive"]
    h1, h2 = st.columns(2)
    h1.metric("Прогноз точнее базового метода «как вчера»" if gain >= 0 else "Ошибка прогноза относительно «как вчера»",
              f"на {gain:.0%}" if gain >= 0 else f"выше на {-gain:.0%}", help="Насколько меньше средняя ошибка прогноза, МВт")
    if mdl["пиков всего"]:
        h2.metric("Ловим перегрузок", f"{mdl['доля обнаруженных']:.0%}", f"против {nv['обнаружено'] / max(nv['пиков всего'], 1):.0%} у «как вчера»", delta_color="off")
    else:
        h2.metric("Ловим перегрузок", "—", "в проверочном периоде нет пиков выше порога", delta_color="off")
    a, b, c, d = st.columns(4)
    a.metric("Пиков в тестовом периоде", mdl["пиков всего"])
    b.metric("Обнаружено", mdl["обнаружено"], f"{mdl['доля обнаруженных']:.0%}", delta_color="off")
    c.metric("Пропущено", mdl["пропущено"])
    d.metric("Ложных тревог", mdl["ложных тревог"])
    st.dataframe(pd.DataFrame({
        "Метод": ["Жарық Сақшы (AI)", "Как вчера в этот час (сейчас вручную)"],
        "Обнаружено пиков": [mdl["обнаружено"], nv["обнаружено"]],
        "Пропущено": [mdl["пропущено"], nv["пропущено"]],
        "Ложных тревог": [mdl["ложных тревог"], nv["ложных тревог"]],
        "Средняя ошибка, МВт": [round(bt["mae"], 3), round(bt["mae_naive"], 3)],
    }), hide_index=True)
    pe, pn = energy.peak_hours_error(bt["frame"])
    st.caption(f"Ошибка прогноза в 10% самых нагруженных часов (самое важное для диспетчера): {pe:.2f} МВт, это {pe / thr:.1%} от порога.")
    if up is None:
        @st.cache_data(show_spinner=False)
        def all_feeders(today_: str, lead_: int, p_: float):
            agg = {"Участок": [], "Пиков": [], "Обнаружено": [], "Пропущено": [], "Ложных тревог": [], "«Как вчера»: обнаружено": [], "«Как вчера»: ложных": []}
            for f in energy.FEEDERS:
                d = load_data(f, today_ + " 00")
                th = energy.default_threshold(d)
                m_, ts_ = get_model(f, today_, round(th, 2))
                b = energy.backtest(m_, d, ts_, th, lead=lead_, p_alert=p_)
                for k, v in zip(agg, [f, b["model"]["пиков всего"], b["model"]["обнаружено"], b["model"]["пропущено"], b["model"]["ложных тревог"], b["naive"]["обнаружено"], b["naive"]["ложных тревог"]]):
                    agg[k].append(v)
            t = pd.DataFrame(agg)
            t.loc[len(t)] = ["ИТОГО по 4 участкам"] + t.iloc[:, 1:].sum().tolist()
            return t
        st.markdown("**Все участки (порог по умолчанию):**")
        st.dataframe(all_feeders(today, lead, p_alert), hide_index=True)
    fr = bt["frame"]
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=fr.time, y=fr.actual, name="Факт", line=dict(color="#334155", width=1)))
    f2.add_trace(go.Scatter(x=fr.time, y=fr.forecast, name=f"Прогноз за {lead} ч", line=dict(color="#2563eb", width=1)))
    f2.add_trace(go.Scatter(x=fr.time[fr.alert], y=fr.forecast[fr.alert], mode="markers", name="Тревога", marker=dict(color="#dc2626", size=4)))
    f2.add_hline(y=thr, line_dash="dash", line_color="#dc2626")
    f2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="МВт", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f2, key="bt_chart")
    st.caption(f"Тестовый период: {pd.Timestamp(TEST_START):%d.%m.%Y} — сегодня; модель эти данные не видела. "
               "Пик = подряд идущие часы выше порога (разрывы до 2 ч объединяются). Обнаружен = тревога была за "
               f"{lead} ч или раньше (допуск ±1 ч). **Данные синтетические.**")

# ---------------- почему такой прогноз
with tab4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Что сильнее всего влияет на прогноз**")
        imp = energy.feature_importance(model, df_f, test_start)
        fi = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation="h", marker_color="#2563eb",
                              text=[f"{v:.0%}" for v in imp.values], textposition="outside"))
        fi.update_layout(height=420, margin=dict(l=10, r=40, t=10, b=10), xaxis_title="Доля в общей важности, %")
        st.plotly_chart(fi, key="fi_chart")
        st.caption("Важность признаков методом перестановки (permutation importance) на проверочном периоде: перемешиваем один признак "
                   "и смотрим, насколько растёт ошибка; доли нормированы так, чтобы в сумме было 100%. "
                   "Модель опирается на ритм потребления (вчера, неделю назад, час суток) и на погоду.")
    with c2:
        st.markdown("**Как температура влияет на нагрузку**")
        h = df_f.iloc[max(0, origin - 24 * 365): origin + 1]
        ev = h[h.time.dt.hour.isin([19, 20, 21])]
        sc = go.Figure(go.Scatter(x=ev.temp, y=ev.load_mw, mode="markers", marker=dict(size=4, color="#f59e0b", opacity=0.45), name="вечерние часы"))
        sc.add_hline(y=thr, line_dash="dash", line_color="#dc2626", annotation_text="Порог")
        sc.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Температура, °C", yaxis_title="Нагрузка в 19–21 ч, МВт")
        st.plotly_chart(sc, key="temp_chart")
        st.caption("Вечерняя нагрузка за последний год. Видна U-форма: и мороз (обогреватели), и жара (кондиционеры) "
                   "разгоняют сеть к порогу — поэтому модели нужен прогноз погоды.")

# ---------------- как работает
with tab3:
    st.markdown("""
#### Где здесь ИИ
Две модели машинного обучения, обученные на истории участка:
1. **Модель прогноза** (градиентный бустинг) — нагрузка на 1–24 ч вперёд по истории потребления, прогнозу погоды и календарю.
   Прогнозирует относительно уровня последних 14 дней, поэтому учитывает рост потребления из-за новых ЖК.
2. **Модель риска** (классификатор) — вероятность превышения порога. Тревога включается по вероятности, а не по одному числу.

Результат работы ИИ — прогноз, вероятность, статус участка и сообщение диспетчеру на русском и казахском.

#### Данные
- **Нагрузка — синтетическая.** Почасовой ряд 01.01.2025 → сегодня для 4 участков: суточный профиль (утренний и вечерний пик),
  выходные, климат Атырау (январь ≈ −8 °C, июль ≈ +27 °C, жара до +40), кондиционеры летом, обогреватели зимой, рост нагрузки
  от новых ЖК, случайный шум и редкие внезапные скачки.
- **Погода в режиме «Сейчас» — реальная** (Open-Meteo, Атырау). В истории — синтетическая.
- **Обучение и проверка разделены:** модель и порог настраиваются только на данных до 01.06.2026; данные с 01.06.2026 используются
  только для проверки.

#### Ограничения прототипа
- Реальных данных АСКУЭ «Атырау Жарык» нет — цифры качества получены на синтетике; на реальных данных модель нужно переобучить.
- Пропускаются в основном мелкие пики (около 1% над порогом, длиной ~1 час); внезапные события (самовольные подключения,
  аварии) по погоде не предсказать.
- Порог условный (99-й перцентиль нагрузки за год); в реальности задаётся энергетиками для каждого фидера.

#### Внедрение в Атырау
Данные АСКУЭ раз в час → прогноз по каждому фидеру → Telegram дежурной смены «Атырау Жарык» и ситуационный центр акимата.
Пилот: 1 месяц, 3–5 фидеров. Работает на обычном компьютере, без GPU и платных API.
""")
