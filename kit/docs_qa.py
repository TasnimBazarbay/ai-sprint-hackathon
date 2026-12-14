"""Кейс 2: ассистент по документам (регламенты, госуслуги, инструкции 1С, архив).

Поиск без внешних эмбеддингов: TF-IDF по символьным n-граммам.
Он одинаково работает для казахского и русского и не требует интернета.
"""
import io

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import llm


def read_file(name: str, data: bytes) -> list[tuple[str, str]]:
    """Возвращает список (источник, текст) — по странице для PDF, по документу для остального."""
    low = name.lower()
    if low.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(f"{name}, стр. {i + 1}", p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if low.endswith(".docx"):
        import docx

        d = docx.Document(io.BytesIO(data))
        return [(name, "\n".join(p.text for p in d.paragraphs))]
    return [(name, data.decode("utf-8", errors="ignore"))]


def chunk(pages: list[tuple[str, str]], size: int = 900, overlap: int = 150) -> list[dict]:
    out = []
    for src, text in pages:
        text = " ".join(text.split())
        for start in range(0, max(len(text), 1), size - overlap):
            piece = text[start : start + size]
            if piece.strip():
                out.append({"source": src, "text": piece})
    return out


class Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.m = self.vec.fit_transform([c["text"] for c in chunks])

    def search(self, query: str, k: int = 4) -> list[dict]:
        sims = cosine_similarity(self.vec.transform([query]), self.m)[0]
        top = sims.argsort()[::-1][:k]
        return [dict(self.chunks[i], score=float(sims[i])) for i in top if sims[i] > 0]


SYSTEM = """Ты помощник госслужащего и жителя Атырауской области.
Отвечай ТОЛЬКО по фрагментам документов ниже. Если ответа в них нет, так и скажи.
После каждого утверждения ставь ссылку на источник в квадратных скобках, например [1].
Отвечай на языке вопроса (казахский или русский)."""


def answer(index: Index, question: str) -> tuple[str, list[dict]]:
    hits = index.search(question)
    if not hits:
        return "В загруженных документах ответа не нашлось.", []
    ctx = "\n\n".join(f"[{i + 1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
    try:
        text = llm.chat(SYSTEM, f"Фрагменты:\n{ctx}\n\nВопрос: {question}")
    except Exception:
        text = "Офлайн-режим: вот самые подходящие фрагменты.\n\n" + "\n\n".join(
            f"[{i + 1}] {h['text'][:400]}…" for i, h in enumerate(hits)
        )
    return text, hits
