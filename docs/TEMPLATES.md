# Шаблоны с GitHub — что брать под какой кейс

Основа на хакатоне — папка `kit/`. Отсюда берём куски, если кейс уйдёт в сторону. Лёгкие шаблоны лежат в архиве gh-templates.zip (папки ниже), большие — ставятся через pip.

| Папка | Под какой кейс | Что взять | Стек | Лицензия |
| --- | --- | --- | --- | --- |
| `claude-cookbooks/capabilities/classification` | Обращения, классификация | Промпты и оценку точности классификации | Jupyter, Python | MIT |
| `claude-cookbooks/capabilities/retrieval_augmented_generation` | Ассистент по документам | Улучшенный RAG и как мерить качество | Jupyter, Python | MIT |
| `claude-cookbooks/tool_use` | AI-агент | Как дать модели инструменты (поиск, заявка, расчёт) | Jupyter, Python | MIT |
| `claude-quickstarts/agents` | AI-агент для бизнеса/госуслуг | Минимальный агент с инструментами — 1 файл | Python | MIT |
| `claude-quickstarts/customer-support-agent` | Чат-бот поддержки с базой знаний | Красивый готовый интерфейс чата | Next.js, TypeScript | MIT |
| `claude-quickstarts/financial-data-analyst` | Бюджет, расходы, «чат с таблицей» | Загрузка CSV → ответы и графики | Next.js, TypeScript | MIT |
| `llm-examples` | Любой чат на Streamlit | Чат, чат с файлом, чат с поиском — по странице на пример | Streamlit | Apache-2.0 |
| `population-dashboard` | Дашборд по районам | Вёрстка дашборда: карта, метрики, боковая панель | Streamlit | — |
| `civiroute-ai` | Обращения граждан | Идеи: роутинг жалоб по департаментам (только как образец) | Node + Python | GPL-2.0 — код не копировать в закрытый продукт |

## Большие проекты — не скачаны, ставить через pip при необходимости

| Проект | Кейс | Установка |
| --- | --- | --- |
| [docling](https://github.com/docling-project/docling) | Архив, сканы, PDF → текст и таблицы | `pip install docling` |
| [marker](https://github.com/datalab-to/marker) | PDF → Markdown/JSON | `pip install marker-pdf` |
| [ultralytics (YOLO)](https://github.com/ultralytics/ultralytics) | Видеоаналитика: люди, машины | `pip install ultralytics` (AGPL-3.0) |
| [supervision](https://github.com/roboflow/supervision) | Подсчёт объектов в зонах, линии пересечения | `pip install supervision` |
| [pandas-ai](https://github.com/sinaptik-ai/pandas-ai) | «Спроси таблицу» на естественном языке | `pip install pandasai` |
| [whisper](https://github.com/openai/whisper) | Голосовые обращения → текст | `pip install openai-whisper` (тяжёлый, лучше API) |
| [IS2AI/TurkicASR](https://github.com/IS2AI/TurkicASR) | Распознавание казахской речи | см. README |
| [IS2AI/Kazakh_TTS](https://github.com/IS2AI/Kazakh_TTS) | Озвучка ответа на казахском | см. README |
| [HKR_Dataset](https://github.com/abdoelsayed2016/HKR_Dataset) | Рукописный казахский/русский (архивы) | датасет |
| [awesome-kaz-datasets](https://github.com/Allessyer/awesome-kaz-datasets) | Казахские датасеты для любого кейса | список ссылок |
| [full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | Если нужен «настоящий» веб-продукт | только если есть 2 сильных разработчика — за 4 часа рискованно |

Правило: за 4 часа не тащите новый фреймворк. Берите кусок кода или промпт и вставляйте в наш kit.
