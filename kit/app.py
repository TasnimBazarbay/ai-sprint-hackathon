"""AI Sprint — стартовый набор. Запуск: streamlit run app.py"""
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

import anomalies
import appeals
import docs_qa
import llm

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="AI Sprint — Atyrau", page_icon="🤖", layout="wide")

# ---------- Шапка: переименуйте под ваш кейс ----------
st.title("Название продукта")
st.caption("Одна фраза: что делает и для кого. Например: «AI-диспетчер обращений жителей Атырау: классифицирует, направляет и отвечает за секунды»")
st.sidebar.markdown(f"**Режим LLM:** `{llm.provider_name()}`")
st.sidebar.caption("offline = работает без интернета на правилах. Чтобы включить AI, задайте ANTHROPIC_API_KEY или OPENAI_API_KEY.")

tab1, tab2, tab3 = st.tabs(["📨 Обращения жителей", "📚 Ассистент по документам", "📊 Аномалии в данных"])

# ---------- 1. Обращения ----------
with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Новое обращение")
        examples = [
            "В мкр. Нурсая уже 6 часов нет света, дома маленькие дети",
            "Таскала шағын ауданында жылу жоқ, үйде өте суық",
            "Срочно! В подъезде дома в мкр. Жулдыз сильный запах газа",
        ]
        text = st.text_area("Текст (казахский или русский)", examples[0], height=120)
        cols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            if cols[i].button(f"Пример {i + 1}", key=f"ex{i}"):
                text = ex
        if st.button("Разобрать", type="primary") or "last" not in st.session_state:
            st.session_state.last = (text, appeals.classify(text))
    with c2:
        if "last" in st.session_state:
            _, r = st.session_state.last
            color = {"высокая": "🔴", "средняя": "🟠", "низкая": "🟢"}.get(r.get("urgency"), "⚪")
            st.subheader(f"{color} {r.get('category')}")
            st.write(f"**Срочность:** {r.get('urgency')}  ·  **Район:** {r.get('district') or '—'}")
            st.write(f"**Ответственный:** {r.get('owner')}")
            st.caption(f"Решение приняли: {r.get('route', '—')}")
            st.info(r.get("summary", ""))
            st.write("**Черновик ответа (рус):**", r.get("reply_ru", ""))
            st.write("**Жауап жобасы (қаз):**", r.get("reply_kz", ""))

    st.divider()
    st.subheader("Пакетная обработка и карта проблем")
    up = st.file_uploader("CSV с колонкой text (по умолчанию — демо 240 обращений)", type="csv", key="appeals_csv")
    df = pd.read_csv(up) if up else pd.read_csv(DATA / "appeals.csv")
    n = st.slider("Сколько обращений разобрать", 10, len(df), min(len(df), 120))
    if st.button("Разобрать пакет"):
        bar = st.progress(0.0)
        out = []
        for i, t in enumerate(df["text"].head(n)):
            out.append(appeals.classify(t))
            bar.progress((i + 1) / n)
        st.session_state.batch = pd.concat([df.head(n).reset_index(drop=True), pd.DataFrame(out)[["category", "urgency", "owner", "route"]]], axis=1)
    if "batch" in st.session_state:
        b = st.session_state.batch
        m1, m2, m3, m4, m5 = st.columns(5)
        m5.metric("Без вызова AI", f"{b.route.str.startswith('правила').mean():.0%}", help="Доля обращений, которые уверенно разобрали бесплатные правила — экономия на модели")
        m1.metric("Обращений", len(b))
        m2.metric("Срочных", int((b.urgency == "высокая").sum()))
        m3.metric("Категорий", b.category.nunique())
        if "true_category" in b:
            m4.metric("Точность на демо", f"{(b.category == b.true_category).mean():.0%}")
        g1, g2 = st.columns(2)
        g1.plotly_chart(px.bar(b.category.value_counts().sort_values(), orientation="h", title="По категориям"))
        if "district" in b:
            pv = b.pivot_table(index="district", columns="category", values="text", aggfunc="count", fill_value=0)
            g2.plotly_chart(px.imshow(pv, aspect="auto", title="Район × проблема (где системные проблемы)"))
        st.dataframe(b, height=300)
        st.download_button("Скачать результат CSV", b.to_csv(index=False).encode("utf-8"), "appeals_routed.csv")

# ---------- 2. Документы ----------
with tab2:
    st.subheader("Задайте вопрос по документам")
    files = st.file_uploader("PDF / DOCX / TXT (по умолчанию — демо-регламент)", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    pages = []
    if files:
        for f in files:
            pages += docs_qa.read_file(f.name, f.read())
    else:
        pages = docs_qa.read_file("reglament.txt", open(DATA / "reglament.txt", "rb").read())
    idx = docs_qa.Index(docs_qa.chunk(pages))
    st.caption(f"Проиндексировано фрагментов: {len(idx.chunks)}")
    q = st.text_input("Вопрос", "За сколько дней должны ответить на обращение? А если пахнет газом?")
    if st.button("Спросить", type="primary"):
        ans, hits = docs_qa.answer(idx, q)
        st.markdown(ans)
        with st.expander("Источники"):
            for i, h in enumerate(hits):
                st.markdown(f"**[{i + 1}] {h['source']}** (релевантность {h['score']:.2f})\n\n{h['text'][:500]}…")

# ---------- 3. Аномалии ----------
with tab3:
    st.subheader("Поиск подозрительных записей")
    up2 = st.file_uploader("Любой CSV (по умолчанию — демо расходов бюджета)", type="csv", key="anom")
    d = pd.read_csv(up2) if up2 else pd.read_csv(DATA / "expenses.csv")
    num_cols = d.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in d.columns if d[c].dtype == object]
    c1, c2 = st.columns(2)
    val = c1.selectbox("Что проверяем", num_cols, index=num_cols.index("цена_за_ед") if "цена_за_ед" in num_cols else 0)
    grp = c2.selectbox("Сравнивать внутри группы", [None] + cat_cols, index=1 if "статья" in cat_cols else 0)
    res = anomalies.detect(d, val, grp)
    an = res[res["аномалия"]]
    m1, m2 = st.columns(2)
    m1.metric("Записей", len(res))
    m2.metric("Подозрительных", len(an))
    st.plotly_chart(px.strip(res, x=grp, y=val, color="аномалия", hover_data=res.columns, title="Красные точки — аномалии"))
    st.dataframe(an.drop(columns=["iso"]))
    if st.button("Объяснить находки (AI)"):
        st.markdown(anomalies.explain(an, "расходы бюджета Атырауской области"))
