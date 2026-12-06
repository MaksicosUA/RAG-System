# RAG-System — архітектура

> **Статус: ПОГОДЖЕНО власником** (2026-11-23). Цей документ — джерело правди. Зміни — тільки через ADR у `docs/memory/decisions/`.
> Деталі реалізації (схеми, API, алгоритми, критерії) — у [TECH_SPEC.md](TECH_SPEC.md). Задачі та рішення (ADR) ведуться локально в `docs/memory/` (не в git).

---

## 1. Мета і межі

Локальна RAG-система гібридного пошуку, яку LLM-агенти (будь-які MCP-сумісні клієнти: IDE-асистенти, CLI-агенти, власні скрипти) використовують як інструмент через **MCP**.

**Що робить:** індексує код, техдокументацію, PDF/DOCX і спільну пам'ять агентів; за запитом повертає найрелевантніші фрагменти з точними посиланнями (файл:рядки / сторінка / розділ).

**Чого не робить (свідомо):** не генерує відповіді. Генерацію робить модель-клієнт — RAG тільки знаходить і ранжує. Так простіше, дешевше і без «подвійного LLM».

### MVP вважається готовим, коли
1. Індексуються всі 4 типи джерел: код, MD/HTML, PDF/DOCX, пам'ять агентів.
2. `search` працює через MCP щонайменше з двома різними MCP-клієнтами.
3. На eval-наборі `hybrid + rerank` перемагає кожен режим окремо (Recall@10, nDCG@10).
4. Латентність без кешу p95 < 600 мс, з кешем < 20 мс.
5. Повторна індексація обробляє тільки змінені файли.

---

## 2. Прийняті рішення

| Питання | Рішення | Чому |
|---|---|---|
| Корпус | код + MD/HTML + PDF/DOCX + пам'ять агентів | відповідь власника |
| Мова | переважно англійська | → стандартний стемер Snowball EN, англо-орієнтовані моделі |
| Моделі | локально на RTX 3060 (12 ГБ) | приватно, безкоштовно |
| Dense-модель | `Qwen/Qwen3-Embedding-0.6B` (1024d, контекст 32k) | сильна на коді й тексті, ~1.2 ГБ VRAM у fp16 |
| Reranker | `BAAI/bge-reranker-v2-m3` (cross-encoder) | перевірений, ~1.1 ГБ VRAM у fp16 |
| Запуск моделей | власний **model-server** (sentence-transformers + torch CUDA) з TEI-сумісним API `/embed`, `/rerank` | без Docker і sudo; моделі в GPU один раз на всіх (MCP-сервер, `rag ingest`); пізніше можна замінити на справжній TEI, просто змінивши URL |
| Сховище | **Qdrant** (нативний бінарник, без Docker): dense + sparse(BM25) в одній колекції | гібрид і RRF-злиття на боці сервера, фільтри по payload |
| BM25 | власний code-aware токенізатор → sparse-вектори, IDF рахує Qdrant | стандартний BM25 не розуміє `getUserById` / `snake_case` |
| Кеш | **Redis** — власний екземпляр на порту 6380 (системний `redis-server` 7.0), 3 рівні | ізольовано від системного Redis на 6379; див. §4.6 |
| MCP | офіційний Python `mcp` SDK, транспорт **streamable HTTP** | один сервер на всіх клієнтів → моделі в GPU один раз |
| Мова коду | Python 3.12, `uv`, `ruff`, `pyright`, `pytest` | |
| Розробка | один розробник; кожну задачу перевіряє окремий агент-тестувальник, далі рев'ю і приймання власником | відповідь власника (ADR-002) |
| Інфраструктура | **без Docker, без sudo**: усе — процеси користувача `max`, `make up` / `make down` | у `max` немає sudo і доступу до Docker |

Кандидати на порівняння в eval (не за замовчуванням): `Alibaba-NLP/gte-modernbert-base` (embed), `Alibaba-NLP/gte-reranker-modernbert-base` (rerank, швидший).

---

## 3. Загальна схема

```
   клієнт A      клієнт B      інша модель
       │             │              │
       └─────────────┼──────────────┘
                     │  MCP · streamable HTTP · 127.0.0.1:8765/mcp
             ┌───────▼────────┐
             │   MCP-сервер   │  search · get_chunk · get_document · list_sources · reindex
             └───────┬────────┘
                     │
   ┌─────────────────▼──────────────────────────────────────────────┐
   │ QUERY PIPELINE                                                  │
   │                                                                 │
   │  query ─► [L2 кеш результатів] ──hit──────────────────► відповідь
   │              │ miss                                             │
   │              ├─► dense embed ─[L1 кеш]─► model-server /embed    │
   │              └─► BM25 sparse encode (CPU, локально)             │
   │                        │                                        │
   │              Qdrant Query API: prefetch dense(50) + bm25(50)    │
   │                        └─► RRF fusion ─► top-50 кандидатів      │
   │                                   │                             │
   │              Reranker ─[L3 кеш]─► model-server /rerank ─► top-k │
   │                                   │                             │
   │              пост-обробка: поріг, злиття сусідів, ліміт на док  │
   │                                   └─► [запис у L2] ─► відповідь │
   └─────────────────────────────────────────────────────────────────┘

   ┌─────────────────────────────────────────────────────────────────┐
   │ INGEST PIPELINE  (`rag ingest`, MCP `reindex`, `rag watch`)     │
   │                                                                 │
   │  sources.yaml ─► сканер (.gitignore, excludes) ─► manifest diff │
   │     ─► loader (code / md / html / pdf / docx / memory)          │
   │     ─► chunker (tree-sitter / заголовки / вікно)                │
   │     ─► dense embed (model-server) + BM25 encode                 │
   │     ─► Qdrant upsert, видалення старих чанків ─► index_version++│
   └─────────────────────────────────────────────────────────────────┘
```

---

## 4. Компоненти

### 4.1 Джерела та завантаження (ingest)

Джерела описуються в `config/sources.yaml`:

```yaml
sources:
  - id: rag-system
    kind: repo                      # repo | files | memory
    path: "/media/maksicos/fur_Project/DevShared/RAG-System"
    exclude: ["data/**", ".venv/**", ".worktrees/**"]
  - id: agent-memory
    kind: memory
    path: "/media/maksicos/fur_Project/DevShared/RAG-System/docs/memory"
  - id: tech-docs
    kind: files
    path: "/media/maksicos/fur_Project/DevShared/corpus/tech-docs"        # приклад
    include: ["**/*.pdf", "**/*.docx", "**/*.md", "**/*.html"]
```

**Сканер:** поважає `.gitignore` (`pathspec`), дефолтні винятки (`node_modules`, `.venv`, `dist`, `build`, lock-файли, мініфікований код, бінарники), ліміт розміру файлу (за замовчуванням 2 МБ).

**Авто-переіндексація** (ADR-013): процес `rag watch` кожні 5 с будує план інкрементального ingest лише для читання, тим самим сканером. Коли зміни вщухли на 2 с, він запускає ingest змінених джерел. Так індекс наздоганяє правки за секунди, зокрема незакомічені правки, пам'ять агентів і зміни, зроблені, поки процес не працював.

**Loaders** (кожен повертає `Document` з нормалізованим текстом і метаданими):

| Тип | Інструмент | Що зберігаємо |
|---|---|---|
| код | читання як є + визначення мови за розширенням | мова, рядки |
| Markdown | як є | заголовки |
| HTML | `trafilatura` / `markdownify` → Markdown | заголовки |
| PDF | `pymupdf4llm` → Markdown з маркерами сторінок | сторінки, заголовки |
| DOCX | `mammoth` → HTML → Markdown | заголовки |
| пам'ять агентів | Markdown + frontmatter | автор, тип запису, дата |

Складні/скановані PDF (OCR, таблиці) — `docling` як опціональний extra у фазі 3 (важкий, +2–3 ГБ).

### 4.2 Чанкінг

| Тип | Стратегія | Розмір |
|---|---|---|
| код | **tree-sitter** (`tree-sitter-language-pack`): функції/класи/методи; дрібні зливаються, великі діляться | ціль 400, макс 1000 токенів |
| код без граматики | вікно по рядках | 60 рядків, overlap 10 |
| MD/HTML/PDF/DOCX | за заголовками → абзаци; breadcrumbs розділів | ціль 500, overlap ~15% |
| пам'ять | один запис/розділ = один чанк | до 800 токенів |

**Контекстний заголовок.** До тексту для ембедингу (не до тексту для показу) додається шапка:
```
File: src/rag/retrieval/hybrid.py
Symbol: HybridRetriever.search
Section: Retrieval > Fusion
```
Це дешевий варіант contextual retrieval: чанк «знає», звідки він.

Токени рахуються токенізатором embedding-моделі (`tokenizers`, без torch).

### 4.3 BM25 (code-aware)

1. lowercase → розбиття за не-алфавітно-цифровими символами;
2. ідентифікатори розбиваються на частини (`getUserById` → `get user by id`; `snake_case`, `kebab-case`, цифри), **оригінальний токен теж зберігається** (`getuserbyid`);
3. стоп-слова EN — тільки для прози (не для коду);
4. стемер Snowball EN (`py-rust-stemmers`);
5. терм → індекс через `mmh3` (32-бітний хеш, без словника);
6. значення в документі = TF-частина BM25: `tf·(k1+1) / (tf + k1·(1−b+b·dl/avgdl))`, `k1=1.2`, `b=0.75`;
7. запит = 1.0 на кожен унікальний терм; **IDF рахує Qdrant** (`modifier: idf`) і оновлює сам при зміні корпусу.

`avgdl` оцінюється під час індексації і зберігається в стані; при різкій зміні корпусу виконується повна переіндексація.

### 4.4 Індекс (Qdrant)

Колекція `kb_v1` + аліас `kb`. Зміна embedding-моделі = нова колекція `kb_v2`, повна індексація, перемикання аліасу, видалення старої (blue-green, без простою).

```
vectors:         dense  → size 1024, cosine, HNSW (m=16, ef_construct=128)
sparse_vectors:  bm25   → modifier: idf
quantization:    scalar int8 (always_ram) — 4× менше RAM на dense
payload indexes: source_id, doc_type, language, path, path_prefixes, doc_id (усі keyword)
```

**Payload чанка** (він же — спільний контракт між ingest і retrieval):
```json
{
  "chunk_id": "uuid5(doc_id, chunk_index)",
  "doc_id": "sha1(source_id:path)",
  "source_id": "rag-system",
  "doc_type": "code | markdown | html | pdf | docx | memory",
  "path": "src/rag/retrieval/hybrid.py",
  "path_prefixes": ["src", "src/rag", "src/rag/retrieval", "src/rag/retrieval/hybrid.py"],
  "language": "python",
  "title": "…",
  "breadcrumbs": ["Retrieval", "Fusion"],
  "symbol": "HybridRetriever.search",
  "start_line": 40, "end_line": 88,
  "page_start": null, "page_end": null,
  "chunk_index": 5,
  "text": "…текст для показу…",
  "content_hash": "sha256",
  "token_count": 312,
  "indexed_at": "2026-11-23T20:00:00Z",
  "index_version": 17
}
```

**Manifest** (`data/state.db`, SQLite): `doc_id, source_id, path, content_hash, mtime, size, chunk_count, bm25_terms, indexed_at, status, error` (ADR-008). Інкрементальність: незмінний хеш → пропуск; змінений → видалити старі точки і вставити нові; файл зник → видалити точки. Ingest ідемпотентний.

### 4.5 Пошук (retrieval pipeline)

1. Нормалізація запиту → перевірка **L2**.
2. Паралельно: dense-ембединг запиту (з інструкцією Qwen3 для запитів, кеш **L1**) і BM25-кодування.
3. Qdrant Query API: `prefetch=[dense limit 50, bm25 limit 50]` з однаковим фільтром → `fusion: rrf` → 50 кандидатів.
4. Rerank top-N (за замовчуванням 40) через model-server `/rerank`, пасажі обрізаються до 512 токенів; оцінки кешуються в **L3**.
5. Пост-обробка: мінімальний поріг оцінки, злиття суміжних чанків одного документа, не більше 3 чанків з документа, `top_k`.
6. Запис у L2 → відповідь.

**Режими** (для eval і дебагу): `hybrid` (за замовчуванням), `dense`, `bm25`; `rerank: true|false`.

**Деградація замість падіння:**
- reranker недоступний → результати RRF з прапорцем `reranked: false`;
- model-server недоступний → тільки BM25 + попередження;
- Redis недоступний → робота без кешу.

**Цілі латентності** (без кешу): embed ~20 мс, Qdrant ~20 мс, rerank 40×512 на 3060 ~150–300 мс → p95 < 600 мс.

### 4.6 Кеш (Redis)

| Рівень | Що | Ключ | TTL | Інвалідація |
|---|---|---|---|---|
| **L1** ембединги запитів | вектор | `emb:{model}:{sha256(текст з інструкцією)}` | 30 днів | не потрібна (ключ за вмістом) |
| **L2** результати | готова відповідь `search` (деградовані не кешуються) | `res:{index_version}:{sha256(canonical_json(query, filters, mode, top_k, rerank, max_chars, pipeline_ver))}` | 24 год | автоматично: `index_version++` після ingest або зміна налаштувань пошуку (`pipeline_ver`, ADR-007) → старі ключі ніхто не читає, LRU їх витісняє |
| **L3** rerank | оцінка пари | `rr:{reranker}:{sha256(query)}:{sha256(пасаж)}` — саме той текст, який оцінено (ADR-007) | 7 днів | не потрібна (ключ за вмістом) |

Ембединги документів не кешуються в Redis: дублювання прибирає manifest (незмінний `content_hash` → не перераховуємо).
Redis: `maxmemory 512mb`, `allkeys-lru`, без персистентності (це кеш).
Семантичний кеш (схожі запити → та сама відповідь) свідомо **не** в MVP: для пошуку він ризикований, повернемося до нього після eval.

### 4.7 MCP-сервер

Транспорт: streamable HTTP, `127.0.0.1:8765/mcp` (тільки localhost; опційний bearer-токен).

| Tool | Параметри | Повертає |
|---|---|---|
| `search` | `query`, `top_k=8`, `filters{doc_type[], source_id[], language[], path_prefix}`, `mode="hybrid"`, `rerank=true`, `max_chars=12000` | ранжовані фрагменти з посиланнями |
| `get_chunk` | `chunk_id`, `neighbors=0` | чанк ± сусіди (розширення контексту) |
| `get_document` | `path` або `doc_id`, `start_line?`, `end_line?` | документ або його діапазон |
| `list_sources` | — | джерела, кількість документів, час індексації, `index_version` |
| `reindex` | `source_id?`, `path?` | `job_id`; статус через `list_sources` (вмикається прапорцем у конфігу) |

Відповідь `search` — компактний текст для контексту LLM і `structuredContent` (JSON) для програм:
```
[1] src/rag/retrieval/hybrid.py:L40-88 · code/python · HybridRetriever.search · 0.91
<текст>
---
[2] docs/ARCHITECTURE.md § Retrieval > Fusion · markdown · 0.84
<текст>
```

Підключення: будь-який клієнт зі streamable HTTP — сервер `{"type": "http", "url": "http://127.0.0.1:8765/mcp"}`; формат файлу конфігурації залежить від клієнта.

**REST API документів** (ADR-014, TS§11.5) — поруч на тому ж порту, `/api/...`, для автоматизації (n8n):
- статус системи й джерел, документів і операцій;
- запис і нові версії документів;
- видалення з підтвердженням і архів.

Вмикається в конфігу і вимагає окремого токена (`rag api-token`), тож MCP-клієнти до нього не дістаються. API тільки пише файли в джерела з `api.write: true`, індексує їх `rag watch`.

### 4.8 Контракти (`src/rag/core/`)

Пишуться у фазі 0 **до** решти модулів: кожен модуль тестується на фейках незалежно від інших. Сигнатури — за ADR-001 (деталі в TS§3.3):

```python
class Loader(Protocol):
    def supports(self, path: Path) -> bool: ...
    def load(self, path: Path, source: SourceConfig) -> Document: ...

class Chunker(Protocol):
    def chunk(self, doc: Document) -> list[Chunk]: ...

class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...
    def truncate(self, text: str, max_tokens: int) -> str: ...

class SparseEncoder(Protocol):
    def count_terms(self, text: str, doc_type: DocType) -> int: ...
    def encode_documents(self, texts: Sequence[str], doc_types: Sequence[DocType]) -> list[SparseVector]: ...
    def encode_query(self, text: str) -> SparseVector: ...

class DenseEmbedder(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...

class Reranker(Protocol):
    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...

class VectorStore(Protocol):
    async def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None: ...
    async def delete_docs(self, doc_ids: Sequence[str]) -> None: ...
    async def delete_points(self, point_ids: Sequence[str]) -> None: ...
    async def retrieve(self, point_ids: Sequence[str]) -> list[ChunkPayload]: ...
    async def search(self, q: StoreQuery) -> list[Candidate]: ...

class IndexAdmin(Protocol):      # blue-green (TS§8.3)
    async def ensure_collection(self, name: str) -> None: ...
    async def alias_target(self) -> str | None: ...
    async def switch_alias(self, name: str) -> None: ...
    async def drop_collection(self, name: str) -> None: ...
    def store(self, collection: str | None = None) -> VectorStore: ...

class Cache(Protocol):
    async def get(self, key: str) -> bytes | None: ...
    async def set(self, key: str, value: bytes, ttl_s: int) -> None: ...
    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]: ...
    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None: ...
```

Спільні хелпери: `ids.path_prefixes(path)` і `types.chunk_payload(doc, chunk, …)` — payload збирається в одному місці.

Фейки для тестів: `HashEmbedder` (детерміновані вектори), `IdentityReranker`, `WhitespaceTokenCounter`, `DictCache`, `MemoryVectorStore` / `MemoryIndex` (поверх `AsyncQdrantClient(":memory:")`).

---

## 5. Інфраструктура

Без Docker і без sudo: кожен сервіс — звичайний процес користувача `max`. `make up` запускає все у фоні (pid- і log-файли в `data/run/`), `make down` зупиняє, `make status` показує стан.

| Процес | Що це | Порт | Ресурси |
|---|---|---|---|
| qdrant | офіційний статичний бінарник з GitHub Releases у `tools/` (не в git) | 6333 / 6334 | RAM: ~1 ГБ на 1 млн чанків (int8) |
| redis | системний `redis-server` 7.0 з нашим `config/redis.conf` | **6380** | ≤ 512 МБ |
| model-server | `rag models` — FastAPI + sentence-transformers, TEI-сумісні `/embed`, `/rerank`, `/health` | 8081 | ~3–4 ГБ VRAM (обидві моделі fp16) |
| mcp-server | `rag serve` — MCP streamable HTTP | 8765 | легкий, без torch |
| watcher | `rag watch` — авто-переіндексація (ADR-013) | — | легкий, без torch; опитування ≤ 5% одного ядра |

`torch` і моделі — тільки в model-server (опційна група залежностей `models`). MCP-сервер, ingest і тести лишаються легкими.
Коли з'явиться Docker з GPU, model-server замінюється на TEI зміною `embed_url` / `rerank_url` у `config/rag.yaml`, без змін у коді (TEI — одна модель на інстанс, тому URL два; інструкцію Qwen3 для запитів додає клієнт).

Точні версії бінарників і пакетів фіксуються у фазі 0.

**Бюджет:** VRAM ~4 ГБ з 12; диск ~6 ГБ (torch+CUDA у `.venv`) + ~3.5 ГБ моделі + дані — усе на `fur_Project`.

---

## 6. Структура репозиторію

```
RAG-System/
├── AGENTS.md                # правила для всіх, хто пише код
├── scripts/proc.sh          # start | stop | status процесів (для make up / down / status)
├── tools/                   # бінарник qdrant (у .gitignore)
├── .worktrees/              # робочі копії для задач (git worktree, у .gitignore)
├── pyproject.toml           # uv, ruff, pyright, pytest
├── Makefile                 # up / down / check / test / eval / serve
├── config/
│   ├── rag.yaml             # моделі, ліміти, параметри пошуку, кеш
│   └── sources.yaml
├── src/rag/
│   ├── core/                # типи, Protocols, конфіг, помилки   ← СПІЛЬНЕ
│   ├── ingest/              # scanner, loaders/, chunkers/, manifest, pipeline, watch
│   ├── sparse/              # BM25-токенізатор і енкодер
│   ├── providers/           # HTTP-клієнти embed/rerank
│   ├── model_server/        # FastAPI + sentence-transformers
│   ├── store/               # Qdrant: схема, upsert, пошук
│   ├── retrieval/           # pipeline, fusion, пост-обробка
│   ├── cache/               # Redis L1/L2/L3
│   ├── mcp_server/          # tools, форматування відповідей
│   ├── api/                 # REST API документів (FastAPI, /api поруч із /mcp)
│   └── cli.py               # rag ingest | search | eval | serve | watch
├── eval/
│   ├── datasets/*.jsonl     # golden-набори: query → релевантні path/рядки
│   ├── run_eval.py          # Recall@k, MRR@10, nDCG@10, p50/p95
│   └── reports/
├── tests/  unit/ · integration/  (integration = з `make up`)
├── data/                    # qdrant, state.db, кеш моделей (у .gitignore)
└── docs/
    ├── ARCHITECTURE.md      # цей документ
    ├── TECH_SPEC.md         # технічна специфікація
    └── memory/              # локальна робоча пам'ять розробки (у .gitignore, див. §8)
```

---

## 7. Якість

- **Unit-тести** на фейках, без запущених сервісів і GPU: токенізатор, чанкери, loaders, RRF/пост-обробка, ключі кешу, форматування MCP.
- **Integration-тести** (`pytest -m integration`): `make up` → індексація фікстур → пошук.
- **Eval:** `rag eval --dataset eval/datasets/rag_system.jsonl --modes bm25,dense,hybrid,hybrid+rerank` → таблиця метрик у `eval/reports/`. Перший набір (~40 запитів) — по цьому репо та зразках документації, потім по реальних даних власника.
- **`make check`** = ruff + pyright + unit-тести. Це обов'язкова умова, щоб віддати задачу на рев'ю.

---

## 8. Процес розробки

Код пише один розробник у git worktree в `.worktrees/` на гілках `task/T-xxx`. Кожну готову задачу перевіряє окремий **агент-тестувальник**: проганяє `make check`, integration-тести й сценарії з критеріїв задачі, може дописати власні перевірочні тести і повертає результат. Далі — рев'ю, приймання власником і `merge --ff-only` у `main`.
`.worktrees/` прописано в `.gitignore` і в дефолтних винятках сканера, щоб RAG не індексував копії коду.

Правила для всіх, хто працює з кодом, — у `AGENTS.md`. Робочі записи процесу (дошка задач, статус, журнали, ADR, ролі) лежать у `docs/memory/`. Ця папка **не публікується** (`.gitignore`) і має власну локальну історію. Коли RAG запрацює, вона індексується як локальне джерело `agent-memory`.

```
todo ─► in_progress (гілка task/T-xxx) ─► testing ─► review ─► done
                                            │           │
                              тестувальник: тести      рецензент: git diff main...task/T-xxx
                              і звіт у задачі          власник приймає; merge --ff-only
```

---

## 9. План робіт

### Фаза 0 — Фундамент (послідовно)
git init, `uv`-проєкт, бінарник Qdrant, `make up/down/status`, конфіги, **контракти `core/`**, фейки, `make check`, `AGENTS.md`, робоча пам'ять, worktree, налаштування агента-тестувальника, конфіги MCP-клієнтів, задачі фази 1 на дошці.
**Вихід:** `make check` зелений, `make up` піднімає Qdrant + Redis (model-server — у T-111), тестувальник викликається за протоколом.

### Фаза 1 — Модулі

Порядок за залежностями; кожна задача проходить перевірку тестувальником перед рев'ю.

1. T-101 сканер джерел + loaders (code/md/html/pdf/docx/memory)
2. T-102 чанкери (tree-sitter, заголовки, вікно)
3. T-103 BM25 code-aware токенізатор + sparse-енкодер
4. T-111 model-server + HTTP-клієнти embed/rerank (батчі, ретраї, таймаути)
5. T-112 Qdrant store (схема, аліаси, upsert/delete, гібридний запит)
6. T-114 Redis-кеш L1/L2/L3
7. T-104 manifest + інкрементальний ingest + `rag ingest`
8. T-113 retrieval pipeline (режими, rerank, пост-обробка, деградація)
9. T-115 MCP-сервер + `rag serve`

### Фаза 2 — Інтеграція і якість
T-201 golden-набір + `rag eval`; T-202 наскрізна інтеграція, тюнінг параметрів за eval, латентність; підключення MCP-клієнтів; індексація робочої пам'яті.

### Фаза 3 — Розвиток (після MVP)
авто-переіндексація (T-301: процес `rag watch` опитує джерела, ADR-013), REST API документів для n8n (T-302…T-309, ADR-014), Docling + OCR, переписування запитів, семантичний кеш, перехід на TEI/Docker (якщо з'явиться доступ), метрики, авторизація.

---

## 10. Передумови

sudo і Docker **не потрібні**. Перевірено 2026-11-23:

- ✅ диск: проєкт і `data/` на `fur_Project`, вільно ~368 ГБ;
- ✅ GPU доступний користувачу `max` напряму (драйвер 595.99, CUDA 13.2);
- ✅ є `redis-server` 7.0, `gcc`, `make`, `pipx`, Python 3.12 з `venv`, доступ до GitHub і HuggingFace;
- ✅ порти 6333 / 6334 / 6380 / 8081 / 8765 вільні (системний Redis займає тільки 6379).

**Що буде завантажено у фазі 0** (потрібна згода власника):

| Що | Звідки | Розмір |
|---|---|---|
| `uv` | PyPI (`pipx install uv`) | ~40 МБ |
| Qdrant (статичний бінарник) | GitHub Releases `qdrant/qdrant` | ~70 МБ |
| Python-залежності, зокрема `torch` з CUDA | PyPI / download.pytorch.org | ~5–6 ГБ |
| моделі `Qwen3-Embedding-0.6B`, `bge-reranker-v2-m3` | HuggingFace | ~3.5 ГБ |

---

## 11. Ризики та відкриті питання

| Ризик | Що робимо |
|---|---|
| Два Unix-користувачі (`max`, `maksicos`) в одному репо | ACL на `DevShared` уже дають обом `rwx`; для git — `safe.directory` у кожного користувача |
| Qwen3-Embedding потребує свіжих `transformers` / `sentence-transformers` | фіксуємо версії у фазі 0; запасний варіант — `gte-modernbert-base` |
| Сервіси не стартують самі після перезавантаження (без root немає `loginctl enable-linger`) | `make up` на початку роботи; опційно автозапуск через `~/.config/autostart` |
| Спільна IDF для коду й прози в одній колекції | дивимося в eval; якщо шкодить — окремі колекції `code` / `docs` |
| Ліцензія PyMuPDF — AGPL | для особистого/внутрішнього використання ок; для поширення — заміна на `pypdfium2` / Docling |
