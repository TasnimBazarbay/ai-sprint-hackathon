"""Кейс 3: прозрачность расходов и ЖКХ — поиск аномалий в любой таблице."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import llm


def detect(df: pd.DataFrame, value_col: str, group_col: str | None = None, contamination: float = 0.02) -> pd.DataFrame:
    """Помечает строки-выбросы двумя способами: робастный z-score (внутри группы) и IsolationForest."""
    out = df.copy()
    v = pd.to_numeric(out[value_col], errors="coerce")
    out = out[v.notna()].copy()
    v = v[v.notna()]

    def robust_z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median() or 1e-9
        return 0.6745 * (s - med) / mad

    out["z"] = v.groupby(out[group_col]).transform(robust_z) if group_col else robust_z(v)

    num = out.select_dtypes(include=[np.number]).drop(columns=["z"], errors="ignore").fillna(0)
    iso = IsolationForest(contamination=contamination, random_state=42).fit(num)
    out["iso"] = iso.predict(num) == -1
    out["аномалия"] = (out["z"].abs() > 3.5) | out["iso"]
    out["причина"] = np.where(out["z"].abs() > 3.5, "сильно выше/ниже нормы группы", np.where(out["iso"], "необычная комбинация значений", ""))
    return out


def explain(anoms: pd.DataFrame, context: str) -> str:
    if anoms.empty:
        return "Аномалий не найдено."
    table = anoms.drop(columns=["iso"], errors="ignore").head(15).to_csv(index=False)
    try:
        return llm.chat(
            "Ты аналитик акимата. Кратко (до 6 пунктов) объясни на русском, что подозрительно в этих строках и что проверить в первую очередь.",
            f"Контекст: {context}\n\n{table}",
        )
    except Exception:
        return f"Офлайн-режим: найдено {len(anoms)} подозрительных строк. Проверьте их в первую очередь."
