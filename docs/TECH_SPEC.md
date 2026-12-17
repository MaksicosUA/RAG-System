# RAG-System — технічна специфікація

> **Статус: ПОГОДЖЕНО власником** (2026-11-23), разом із рішеннями §17. Доповнює [ARCHITECTURE.md](ARCHITECTURE.md) деталями, потрібними для реалізації та рев'ю.
> Якщо документи розходяться, правда за ARCHITECTURE.md, а розбіжність виправляється через ADR. Зміни — тільки через ADR.

Позначення: **A§4.4** — розділ 4.4 ARCHITECTURE.md, **TS§5** — розділ 5 цього документа.
«**Обов'язково**» — критерій рев'ю. «**Бажано**» — можна відступити, якщо пояснити це в задачі.

---

## 1. Стек і мінімальні версії

Точні версії фіксуються в `uv.lock` у T-001. У таблиці — нижня межа, з якої з'являється потрібна функціональність.

| Компонент | Мін. версія | Навіщо саме ця |
|---|---|---|
| Python | 3.12 | |
| Qdrant (сервер) | 1.10 | Query API (`prefetch` + `fusion`), sparse `modifier: idf` |
| `qdrant-client` | не нижча за major.minor сервера | `AsyncQdrantClient.query_points`, локальний режим `:memory:` |
| `mcp` | 1.10 | streamable HTTP (з 1.8), `structuredContent` (з 1.10) |
| `sentence-transformers` | 2.7 | вимога Qwen3-Embedding |
| `transformers` | 4.51 | вимога Qwen3-Embedding (на старіших — `KeyError: 'qwen3'`) |
| `torch` | збірка з CUDA, сумісна з драйвером | тільки група `models` |
| Redis | 7.0 (системний `redis-server`) | |

Бібліотеки: `pydantic` v2, `pydantic-settings`, `httpx`, `redis` (asyncio), `orjson`, `pyyaml`, `pathspec`, `tree-sitter-language-pack`, `tokenizers`, `py-rust-stemmers`, `mmh3`, `pymupdf4llm`, `mammoth`, `markdownify`, `markdown-it-py`, `trafilatura`, `typer`.

Групи залежностей у `pyproject.toml`:

| Група | Що | Хто ставить |
|---|---|---|
| базова | ingest, retrieval, store, cache, MCP, CLI — **без torch** | усі |
| `models` | `torch`, `sentence-transformers`, `fastapi`, `uvicorn` | тільки машина з GPU |
| `dev` | `ruff`, `pyright`, `pytest`, `pytest-asyncio`, `respx` | усі |

**Обов'язково:** `import rag.mcp_server`, `import rag.ingest`, `import rag.retrieval` не тягнуть `torch` (є тест).

---

## 2. Конфігурація

### 2.1 `config/rag.yaml` — значення за замовчуванням

```yaml
data_dir: data                         # відносно main-checkout (і з worktree теж, ADR-001)
log_level: INFO

models:
  embed_url: http://127.0.0.1:8081     # TEI-сумісний /embed
  rerank_url: http://127.0.0.1:8081    # TEI-сумісний /rerank; у справжньому TEI це окремий інстанс
  embed_model: Qwen/Qwen3-Embedding-0.6B
  embed_dim: 1024
  rerank_model: BAAI/bge-reranker-v2-m3
  query_instruction: >-
    Given a search query about a codebase or technical documentation,
    retrieve relevant code or text passages
  embed_batch_size: 32
  timeout_s: {connect: 2, embed: 30, rerank: 10}
  retries: 2                           # тільки на помилки з'єднання і 5xx

model_server:                          # читає тільки `rag models`
  host: 127.0.0.1
  port: 8081
  device: cuda
  dtype: float16
  embed_max_seq_length: 1280           # чанк ≤1000 токенів + шапка; обмежує VRAM
  rerank_max_length: 512
  max_batch_inputs: 64
  max_rerank_texts: 128

qdrant:
  url: http://127.0.0.1:6333
  alias: kb
  collection_prefix: kb_v              # kb_v1, kb_v2, …
  hnsw: {m: 16, ef_construct: 128}
  search_ef: 128
  upsert_batch: 256

redis:
  url: redis://127.0.0.1:6380/0
  socket_timeout_s: 0.2
  retry_after_s: 30                    # після збою кеш вимикається на цей час
  ttl_s: {embed: 2592000, results: 86400, rerank: 604800}

chunking:
  code_target_tokens: 400
  code_max_tokens: 1000
  code_window_lines: 60
  code_window_overlap: 10
  prose_target_tokens: 500
  prose_max_tokens: 1000
  prose_overlap_ratio: 0.15
  memory_max_tokens: 800

bm25: {k1: 1.2, b: 0.75}

retrieval:
  prefetch_limit: 50
  rerank_enabled: true                 # false: без rerank, сервер моделей без reranker (машина без GPU, ADR-018)
  rerank_top_n: 30                     # ADR-012: p95 < 600 мс на GPU 12 ГБ за найкращої якості
  rerank_passage_tokens: 256           # ADR-012
  rerank_weight: 0.5                   # підсумок = w·rerank + (1−w)·бал сховища/max (ADR-011); 1 = тільки rerank
  min_rerank_score: 0.0                # 0 = поріг вимкнено; підбирається в T-202
  max_chunks_per_doc: 3
  merge_adjacent: true
  default_top_k: 8
  default_max_chars: 12000

mcp:
  host: 127.0.0.1
  port: 8765
  path: /mcp
  allow_reindex: false                 # false → tool `reindex` не реєструється

watch:                                 # `rag watch`, авто-переіндексація (ADR-013, TS§5.6)
  interval_s: 5                        # пауза між опитуваннями джерел
  quiet_s: 2                           # набір змін незмінний стільки часу → ingest

api:                                   # REST API документів поруч із /mcp (ADR-014, TS§11.5)
  enabled: false                       # true: /api на порту MCP; потрібен токен (`rag api-token`)
  archive_days: 90                     # скільки днів зберігаються замінені версії в data/archive/
  max_wait_s: 60                       # найдовше `?wait=` тримає запит до кінця операції
  callbacks:                           # куди операції надсилають результат (ADR-015, TS§11.5)
    allow: [127.0.0.1, localhost]      # хости `callback_url`, без регістру; інший — 422
```

**Валідація** (кожна помилка — `ConfigError` з назвою поля): невідомі ключі заборонені; порти 1–65535; розміри, тайм-аути й TTL > 0; `code_max_tokens`, `prose_max_tokens`, `memory_max_tokens` ≥ 8 (ADR-004); `code_window_overlap < code_window_lines`; `*_target_tokens ≤ *_max_tokens`. Будь-яка проблема з файлом (немає, каталог, не UTF-8, битий YAML) — теж `ConfigError`.

**Перевизначення через оточення:**
- `RAG_CONFIG` — шлях до `rag.yaml`, `RAG_SOURCES` — шлях до `sources.yaml`;
- будь-який ключ через `RAG__<SECTION>__<KEY>` (`pydantic-settings`, `env_nested_delimiter="__"`), наприклад `RAG__RETRIEVAL__RERANK_TOP_N=20`. Змінна `RAG__…`, що не відповідає жодному налаштуванню (описка), дає `ConfigError` з її ім'ям, а не мовчки ігнорується;
- `RAG_MCP_TOKEN` — bearer-токен MCP. Секрети **ніколи** не пишуться в yaml.
- `RAG_API_TOKEN` — bearer-токен REST API (TS§11.5). Якщо змінної немає — файл `RAG_API_TOKEN_FILE`, за замовчуванням `~/.config/rag/api_token`; його створює `rag api-token`.
- `RAG_API_CALLBACK_SECRET` — секрет підпису колбеків REST API (TS§11.5, ADR-015). Без нього `callback_url` не приймається.

### 2.2 `config/sources.yaml`

```yaml
sources:
  - id: rag-system              # ^[a-z0-9][a-z0-9-]*$, унікальний; входить у doc_id → перейменування = --rebuild
    kind: repo                  # repo | files | memory
    path: /abs/path             # абсолютний шлях
    include: ["**/*"]           # gitwildmatch-глоби відносно path
    exclude: []                 # додаються до дефолтних винятків (TS§5.1)
    respect_gitignore: true     # дефолт: true для repo, false для files і memory
    max_file_bytes: 2000000
    api:                        # що може REST API (ADR-014, TS§11.5)
      write: false              # true — тільки для kind: files
      delete: confirm           # allow | confirm | never
```

| `kind` | Що означає |
|---|---|
| `repo` | репозиторій: код і документація, поважає `.gitignore` |
| `files` | папка з документами (PDF/DOCX/MD/HTML) |
| `memory` | спільна пам'ять агентів: усі `.md` отримують `doc_type = memory` |

Конфіг валідується під час старту: неіснуючий `path`, дублікати `id` або неабсолютний шлях дають `ConfigError` з назвою поля.

---

## 3. Моделі даних і контракти (`src/rag/core/`)

Внутрішні структури — `@dataclass(frozen=True, slots=True)`. Конфіг і вхід/вихід MCP — `pydantic` v2.

### 3.1 Типи (`core/types.py`)

```python
DocType = Literal["code", "markdown", "html", "pdf", "docx", "memory"]
SearchMode = Literal["hybrid", "dense", "bm25"]
Degraded = Literal["reranker_unavailable", "embedder_unavailable", "cache_unavailable"]

@dataclass(frozen=True, slots=True)
class PageSpan:
    page: int                  # з 1
    start_line: int            # рядки Document.text, 1-based, включно
    end_line: int

@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    source_id: str
    path: str                  # POSIX, відносно кореня джерела, NFC
    doc_type: DocType
    language: str | None       # "python", "typescript", …; None для прози
    title: str | None
    text: str                  # нормалізований текст (TS§5.2)
    content_hash: str          # sha256 сирих байтів файлу
    mtime: float
    size: int
    pages: tuple[PageSpan, ...] = ()
    meta: Mapping[str, str] = field(default_factory=dict)   # memory: author, type, date

@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int           # 0..n-1 без пропусків
    text: str                  # для показу: рядки start_line..end_line з Document.text
    embed_text: str            # шапка (TS§5.3) + "\n\n" + text; йде в embed, BM25 і rerank
    token_count: int           # токени embed_text
    content_hash: str          # sha256(embed_text)
    start_line: int            # 1-based, включно
    end_line: int
    page_start: int | None     # тільки pdf
    page_end: int | None
    symbol: str | None         # тільки code
    breadcrumbs: tuple[str, ...] = ()

@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: tuple[int, ...]   # u32 (0..2**32-1), унікальні, за зростанням; інакше ValueError
    values: tuple[float, ...]  # та сама довжина

class ChunkPayload(TypedDict):  # рівно поля A§4.4 + path_prefixes (TS§8.2)
    ...

@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    point_id: str              # = chunk_id
    dense: Sequence[float]
    sparse: SparseVector
    payload: ChunkPayload

@dataclass(frozen=True, slots=True)
class StoreQuery:
    dense: Sequence[float] | None    # None → без dense-гілки
    sparse: SparseVector | None      # None → без bm25-гілки; обидва None → ValueError
    filters: SearchFilters
    prefetch_limit: int
    limit: int

@dataclass(frozen=True, slots=True)
class Candidate:
    chunk_id: str
    score: float                     # RRF або оцінка єдиної гілки
    payload: ChunkPayload
```

**Інваріант рядків** (обов'язково, з тестом у T-102): для кожного чанка
`chunk.text == "\n".join(doc.text.split("\n")[start_line-1:end_line])`.
Єдиний виняток: один рядок довший за ліміт токенів (мініфіковані дані). Тоді чанк — частина цього рядка і `start_line == end_line`.

### 3.2 Вхід і вихід пошуку (`core/api.py`, pydantic)

```python
class SearchFilters(BaseModel):
    doc_type: list[DocType] | None = None
    source_id: list[str] | None = None
    language: list[str] | None = None
    path_prefix: str | None = None   # "src/rag" (без / на початку і в кінці)
    # порожній список = «не задано» (як None): клієнти часто шлють doc_type: [] у значенні «будь-який»

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(8, ge=1, le=50)
    filters: SearchFilters = SearchFilters()
    mode: SearchMode = "hybrid"
    rerank: bool = True
    max_chars: int = Field(12000, ge=500, le=50000)

class SearchHit(BaseModel):
    rank: int                        # з 1
    chunk_ids: list[str]             # кілька, якщо сусідні чанки злиті
    doc_id: str
    source_id: str
    path: str
    doc_type: DocType
    language: str | None
    symbol: str | None
    breadcrumbs: list[str]
    start_line: int
    end_line: int
    page_start: int | None
    page_end: int | None
    score: float
    text: str

class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    reranked: bool
    degraded: list[Degraded]
    index_version: int
    hits: list[SearchHit]
    truncated: bool                  # спрацював max_chars
    cache_hit: bool = False          # не кешується, виставляється під час відповіді
    took_ms: float = 0.0             # не кешується
```

### 3.3 Протоколи (`core/protocols.py`)

Повний перелік — A§4.8 (з доповненнями ADR-001). Що додано і навіщо:

| Протокол | Що | Навіщо |
|---|---|---|
| `TokenCounter` | `count`, `truncate` | чанкери тестуються без завантаження токенізатора; справжня реалізація — `tokenizers.Tokenizer.from_pretrained(embed_model)` з кешу HF у `data/models/` |
| `SparseEncoder` | `encode_documents(texts, doc_types)`, `count_terms(text, doc_type)` | стоп-слова тільки в прозі (TS§6.1); двопрохідний avgdl (TS§5.5) |
| `VectorStore` | `delete_points`, `retrieve` | обрізання хвоста чанків (TS§5.5); `get_chunk` і сусіди (TS§11.1) |
| `IndexAdmin` | `ensure_collection`, `alias_target`, `switch_alias`, `drop_collection`, `store` | blue-green `--rebuild` (TS§8.3) |
| `Cache` | `get_many`, `set_many` | L3 через `MGET` і pipeline `SET … EX` (TS§10) |

Вхідні колекції — `Sequence[...]`. Payload будують тільки через `types.chunk_payload(...)` і `ids.path_prefixes(...)`.

### 3.4 Фейки (`core/fakes.py`)

| Фейк | Поведінка |
|---|---|
| `HashEmbedder(dim)` | вектор з `sha256(text)` як seed, нормований; однаковий текст дає однаковий вектор; лічильник `calls` |
| `IdentityReranker` | оцінки в порядку входу: `1.0, 0.99, 0.98, …` до 100 пасажів, далі крок `1/n`; завжди в (0, 1] і строго спадають |
| `WhitespaceTokenCounter` | токени = `len(text.split())` |
| `DictCache(clock)` | `dict` + TTL за ін'єктованим годинником (за замовчуванням `time.monotonic()`) |
| `MemoryVectorStore` / `MemoryIndex` | `VectorStore` / `IndexAdmin` поверх `AsyncQdrantClient(":memory:")` зі схемою TS§8.1. Перевірено: IDF, prefetch + RRF з фільтрами, аліаси працюють як на сервері. Порожній `MatchAny` нічого не знаходить, як у Qdrant |

Кожен фейк проходить статичну перевірку на відповідність своєму протоколу (`_: DenseEmbedder = HashEmbedder(8)` у тесті під pyright).

### 3.5 Помилки (`core/errors.py`)

```
RagError
├── ConfigError
├── SourceError            # джерело недоступне / шлях не існує
├── LoaderError            # конкретний файл не розібрано (path у повідомленні)
├── ProviderUnavailable    # model-server недоступний / таймаут / 5xx після ретраїв
├── StoreError             # Qdrant
├── CacheError             # Redis (ззовні модуля cache не виходить: там лише деградація)
└── IngestLocked           # інший ingest уже йде
```

---

## 4. Ідентифікатори, хеші, серіалізація (`core/ids.py`)

```python
NAMESPACE_RAG = uuid.uuid5(uuid.NAMESPACE_URL, "rag-system")

def doc_id(source_id: str, path: str) -> str:
    return hashlib.sha1(f"{source_id}:{path}".encode()).hexdigest()

def chunk_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(NAMESPACE_RAG, f"{doc_id}:{chunk_index}"))

def canonical_json(obj) -> bytes:   # pydantic → .model_dump(mode="json") перед цим
    return orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)
```

- `path` — POSIX, відносний до кореня джерела, Unicode NFC, без `./`. `\\` — **не** роздільник: у Linux це звичайний символ імені, тож `a\\b.md` і `a/b.md` — різні файли з різними id. Шляхи з `..` або абсолютні відхиляються.
- `chunk_id` детермінований, тож повторна індексація того самого документа перезаписує ті самі точки (TS§5.5).
- Документ: `content_hash = sha256(сирі байти)`. Чанк: `content_hash = sha256(embed_text)`.

---

## 5. Ingest

### 5.1 Сканер (`ingest/scanner.py`)

Порядок перевірок для кожного файлу (перша відмова — файл пропускається з причиною):

1. `include` джерела;
2. дефолтні винятки + `exclude` джерела;
3. `.gitignore` (усі рівні, `pathspec`) і `info/exclude` репозиторію, верхівкою якого є шлях джерела (у linked worktree — спільний, через `.git` → `gitdir` → `commondir`), якщо `respect_gitignore`. `info/exclude` читається першим, тож `.gitignore` може його перекрити, як у git (ADR-010);
4. розмір > `max_file_bytes`;
5. бінарний: є байт `\0` у перших 8 КіБ (крім `.pdf` і `.docx` — їх обробляють свої loaders);
6. мініфікований: `.js`/`.css`/`.json` з рядком довшим за 5000 символів;
7. невідоме розширення (немає loader'а).

Дефолтні винятки:
```
.git/ node_modules/ .venv/ venv/ __pycache__/ dist/ build/ target/ .next/ .cache/
coverage/ .mypy_cache/ .pytest_cache/ .ruff_cache/ data/ tools/ .worktrees/
*.lock package-lock.json pnpm-lock.yaml yarn.lock poetry.lock uv.lock Cargo.lock
*.min.js *.min.css *.map *.pyc *.so *.dll *.exe *.bin *.pt *.safetensors *.onnx
*.sqlite *.db *.png *.jpg *.jpeg *.gif *.ico *.svg *.zip *.tar *.gz *.mp3 *.mp4
```

Результат — відсортований за `path` список. Порядок детермінований.

### 5.2 Loaders (`ingest/loaders/`)

| Розширення | `doc_type` | `language` | Як отримати `text` |
|---|---|---|---|
| `.py` `.js` `.mjs` `.cjs` `.jsx` `.ts` `.tsx` `.go` `.rs` `.java` `.kt` `.c` `.h` `.cpp` `.cc` `.hpp` `.cs` `.rb` `.php` `.sh` `.bash` `.sql`, `Makefile`, `Dockerfile` | `code` | за розширенням або ім'ям | файл як є |
| `.toml` `.yaml` `.yml` `.json` `.ini` | `code` | `toml`, `yaml`, `json`, `ini` | файл як є |
| `.md` `.markdown` `.rst` `.txt` | `markdown` (`memory`, якщо `kind: memory`) | `None` | файл як є |
| `.html` `.htm` | `html` | `None` | `trafilatura.extract(output_format="markdown", include_tables=True)`; якщо порожньо — `markdownify` |
| `.pdf` | `pdf` | `None` | `pymupdf4llm.to_markdown(page_chunks=True)` → сторінки через `\n\n`, `Document.pages` |
| `.docx` | `docx` | `None` | `mammoth.convert_to_html` → `markdownify(heading_style="ATX")` |

Нормалізація (обов'язково):
- кодування — UTF-8. Якщо файл не декодується, `errors="replace"`, а в manifest пишеться попередження;
- `\r\n` і `\r` → `\n`. Більше рядки **не змінюються**: для `code`, `markdown` і `memory` рядок *i* у `text` = рядок *i* у файлі;
- `memory`: frontmatter (YAML між `---`) іде в `meta` (`author`, `type`, `date`), а в `text` його рядки **замінюються порожніми**, щоб нумерація збігалася з файлом;
- `title`: HTML — `<title>` → перший заголовок → ім'я файлу; PDF — назва з метаданих → перший заголовок → ім'я файлу; Markdown, пам'ять і DOCX — перший заголовок → ім'я файлу. Перший заголовок — перший ATX-заголовок із текстом за CommonMark (ADR-005, ADR-006).

Помилка розбору — `LoaderError(path, причина)`. Сканування не падає: документ отримує `status = error`.

### 5.3 Чанкери (`ingest/chunkers/`)

**Код, tree-sitter** (`tree-sitter-language-pack`). У MVP граматики: python, javascript, typescript, tsx, go, rust, java, c, cpp, bash. Решта мов (і конфіги) іде у вікно по рядках.

Алгоритм:
1. Обійти верхній рівень AST. Одиниці — визначення (функції, класи, методи, експорти). Проміжки між ними (імпорти, коментарі, константи) теж стають одиницями.
2. Одиниця ≤ `code_max_tokens` — кандидат. Більша — спуск у дочірні вузли (клас → методи). Якщо дочірніх немає, вона ріжеться вікном по рядках.
3. Сусідні кандидати зливаються, поки злитий чанк ≤ `code_target_tokens` (ADR-004).
4. `symbol` — повне ім'я першого визначення в чанку (`HybridRetriever.search`). Якщо їх кілька, додається `" (+N)"`.

Інваріанти (обов'язково, з тестами):
- кожен непорожній рядок файлу входить рівно в один чанк (у tree-sitter-шляху перекриття немає);
- `token_count ≤ code_max_tokens`;
- `chunk_index` іде підряд від 0;
- однаковий вхід дає однаковий вихід.

**Вікно по рядках:** `code_window_lines` рядків з перекриттям `code_window_overlap`. Якщо вікно перевищує ліміт токенів, воно зменшується.

**Проза** (markdown, html, pdf, docx):
1. Розбиття за ATX-заголовками `#`…`######`. `breadcrumbs` = шлях заголовків до розділу (без `#`). Структуру блоків визначає CommonMark (`markdown-it-py`): заголовок може стояти в пункті списку чи цитаті, але не в блоці коду чи HTML-блоці; setext-заголовок і заголовок без тексту розділу не починають (ADR-005).
2. Розділ ≤ `prose_max_tokens` — один чанк. Дрібні сусідні розділи зливаються, поки злитий чанк ≤ `prose_target_tokens`: група, що почалася з розділу рівня L, бере його підрозділи й сусідів рівня L, але не розділ вищого рівня. `breadcrumbs` злитого чанка — спільний префікс шляхів його розділів (ADR-003).
3. Більший розділ ділиться за абзацами (порожній рядок) до `prose_target_tokens`. Абзац > max ділиться за реченнями, далі за рядками.
4. Перекриття: на початок наступного чанка додаються **цілі** абзаци або речення з кінця попереднього, ≈ `prose_overlap_ratio` токенів (допуск 5–25%).
5. Блоки коду (огороджені ```` ``` ```` і з відступом, межі за CommonMark, зокрема в пунктах списку й цитатах) не розрізаються, якщо вони ≤ max. Якщо заголовок над блоком разом із ним перевищує max, заголовок іде окремим чанком (ADR-004).
6. PDF: `page_start`/`page_end` з `Document.pages`.

**Пам'ять:** кожен розділ `##` — один чанк. Файл без `##` — один чанк. Більше `memory_max_tokens` — правила прози.

**Шапка `embed_text`.** Рядки без значення пропускаються, після шапки йде порожній рядок:
```
File: {path}
Symbol: {symbol}
Section: {breadcrumbs через " > "}
Page: {page_start}-{page_end}
```

Шапка займає не більше половини ліміту свого типу документа. Довша скорочується, поки не вміститься: провідні каталоги шляху замінюються на `...` (`File: .../x.py`), далі пропускаються рядки `Page`, `Section` і `Symbol`, в останню чергу рядок `File:` обрізається за токенами. Поля чанка (`path` документа, `symbol`, `breadcrumbs`, сторінки) не змінюються (ADR-004).

**Розміри** (`max`, `target`) — це точний `token_count` чанка, тобто токени `embed_text` разом із шапкою. Сума токенів окремих рядків служить лише для планування (ADR-004). Якщо ліміт не вміщує шапку й один символ тексту, чанкер кидає `ConfigError`.

### 5.4 Manifest (`data/state.db`, SQLite, WAL)

```sql
CREATE TABLE documents (
  doc_id       TEXT PRIMARY KEY,
  source_id    TEXT NOT NULL,
  path         TEXT NOT NULL,
  doc_type     TEXT,
  content_hash TEXT NOT NULL,
  mtime        REAL NOT NULL,
  size         INTEGER NOT NULL,
  chunk_count  INTEGER NOT NULL DEFAULT 0,  -- точки, що можуть бути в колекції (після збою — верхня межа)
  bm25_terms   INTEGER NOT NULL DEFAULT 0,  -- сума BM25-термів чанків (ADR-008)
  indexed_at   TEXT,                       -- ISO-8601 UTC
  status       TEXT NOT NULL CHECK (status IN ('ok','error','skipped')),
  error        TEXT,                       -- для ok: попередження loader'а
  UNIQUE (source_id, path)
);
CREATE TABLE doc_text (                    -- для get_document і злиття сусідів
  doc_id     TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
  text       TEXT NOT NULL,
  pages_json TEXT                          -- PageSpan[] для pdf
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
  -- schema_version, index_version, collection, bm25_avgdl, bm25_total_terms, bm25_chunk_count,
  -- writes_pending, switch_pending (позначки перерваного прогону, ADR-008)
CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY, source_id TEXT, path TEXT,
  status TEXT CHECK (status IN ('running','ok','partial','error')),
  started_at TEXT, finished_at TEXT, stats_json TEXT, error TEXT
);
```

Схема мігрується за `meta.schema_version`. На старті — `CREATE TABLE IF NOT EXISTS` і послідовні міграції. Поточна версія — 1.

### 5.5 Алгоритм ingest (`ingest/pipeline.py`)

1. `fcntl.flock(data/run/ingest.lock, LOCK_EX | LOCK_NB)`. Якщо зайнято — `IngestLocked` (CLI: exit 1, MCP: помилка tool).
2. Сканування → множина `(source_id, path)`.
3. Diff з manifest:
   - немає в manifest → **новий**;
   - `mtime` або `size` змінились → перерахувати `sha256`; хеш інший → **змінений**, той самий → оновити `mtime` і пропустити;
   - є в manifest, немає на диску → **видалений**;
   - рядок зі `status = error` → обробляється знову, навіть без змін;
   - інакше → **без змін** (файл навіть не читається).

   Diff охоплює лише вибрані джерела (`--source`) і шлях (`--path`). Документи джерел, яких немає в `sources.yaml`, лишаються до `--rebuild` (ADR-008).
4. Нові та змінені: load → chunk → BM25-кодування → dense-ембединги батчами `embed_batch_size`.
5. Запис у Qdrant (`wait=true`) для кожного документа:
   - upsert усіх чанків. `chunk_id` детермінований, тож точки 0..n-1 **перезаписуються**;
   - якщо раніше чанків було більше (`old_chunk_count > n`), видаляються точки з ID `chunk_id(doc_id, i)` для `i ∈ [n, old)`;
   - видалений файл → `delete(filter doc_id = X)`.

   Так документ не зникає з пошуку посеред оновлення.
6. Manifest і `doc_text` оновлюються **після** успішного запису в Qdrant, одна транзакція на документ. Перед записом точок рядок документа стає `error` («запис не завершено») з межею `chunk_count`. Якщо прогін перервуть, наступний доробить документ або, якщо файлу вже немає, видалить його точки (ADR-008).
7. Помилка в одному документі: `status = error` і текст помилки, решта йде далі. Exit code 3 (`partial`). Якщо 3 документи поспіль (у порядку обробки) упали через недоступний сервіс (`ProviderUnavailable`, `StoreError`), прогін зупиняється, решта лишається на наступний прогін: exit 1, `jobs.status = error` (ADR-008). Будь-який інший результат документа (успіх чи його власна помилка) обнуляє лічильник. Після зупинки результати документів не записуються.
8. Якщо щось додалося, змінилося або видалилося — `index_version += 1` (одна транзакція наприкінці). Перед першим записом у сховище прогін ставить `meta.writes_pending`. Якщо прогін не дійшов до кінця, наступний підніме версію, навіть коли сам нічого не змінює (ADR-008).
9. Підсумок: `added / updated / deleted / unchanged / skipped / errors / duration_s` у stdout і `jobs.stats_json`.

**avgdl для BM25.** На першому і на `--full` прогоні спочатку токенізуються всі чанки (CPU, дешево), рахується `avgdl`, пишеться в `meta.bm25_avgdl`, і тільки потім кодується. Інкрементальні прогони беруть збережене значення й оновлюють `bm25_total_terms` / `bm25_chunk_count`: наприкінці кожного прогону це `SUM(bm25_terms)` і `SUM(chunk_count)` документів `ok` (ADR-008). Якщо фактичний `avgdl` відхилився від збереженого більше ніж на 25%, `rag status` радить `rag ingest --full`.

**Режими:**
- без прапорців — інкрементально в аліас `kb`;
- `--full` — переобробити всі документи в поточну колекцію;
- `--rebuild` — нова колекція `kb_v{n+1}`, повна індексація всіх налаштованих джерел, атомарне перемикання аліасу, видалення старої (TS§8.3). Manifest переписується однією транзакцією після перемикання. Перед перемиканням у `meta.switch_pending` записується нова колекція. Якщо запис manifest не вдався, аліас повертається на стару колекцію. Прогін без `--rebuild` відмовляє (exit 1), якщо аліас уже показує на `switch_pending` (rebuild перервано між перемиканням і записом manifest, зокрема перший rebuild без попереднього аліасу) або розходиться з `meta.collection`. `--rebuild` видаляє і колишню колекцію аліасу, і названу в manifest. Не поєднується з `--source` і `--path`;
- `--dry-run` — тільки показати diff: без блокування, без запису й без звернень до сервісів. `state.db` відкривається лише для читання, без міграцій і без очікування на запис. Якщо файл ніхто не відкрив, читання `immutable`: службові файли WAL не створюються, працює й у каталозі лише для читання. `rag status` читає так само.

`--path PATH` — шлях у файловій системі (абсолютний або від поточного каталогу) всередині вибраного джерела: файл або каталог.

### 5.6 Авто-переіндексація (`ingest/watch.py`, `rag watch`, ADR-013)

Окремий процес (`proc.sh … watch`, входить у `make up`) опитує джерела й сам запускає інкрементальний ingest.

1. Кожні `watch.interval_s` — план усіх джерел лише для читання, як у `--dry-run` (сканер і diff кроку 3). Якщо опитування довше за 5% паузи, пауза росте: `max(interval_s, час опитування / 0.05)`.
2. Зміна — це новий, змінений, видалений файл, файл з новим `mtime` при тому самому вмісті, а також рядок `error`. Її ключ — `(source_id, path, mtime, size)`.
3. Ingest (`--source` джерел зі змінами) стартує, коли набір змін однаковий на двох опитуваннях з інтервалом `watch.quiet_s`. Якщо набір не вщухає 60 с від першої зміни, ingest стартує однаково.
4. Документ, що впав з власної помилки (`DocError.service = false`), не повторюється, доки його ключ не зміниться.
5. Повтор з паузою `interval_s · 2ⁿ`, не більше 300 с, якщо:
   - прогін зупинився (`error`);
   - документ упав через сервіс (`ProviderUnavailable`, `StoreError`);
   - прогін не стартував (`RagError`, інша помилка);
   - `state.db` не читається.
   Успішний прогін обнуляє лічильник.
6. `IngestLocked` (працює `rag ingest` або `reindex`) — повтор на наступному опитуванні, без паузи-штрафу.
7. Джерело, яке не вдається просканувати, пропускається, решта працює. Попередження пишеться в лог один раз, коли проблема з'являється або змінюється. Так само пропускається джерело, де не лишилося жодного файлу, а в індексі є його документи: це радше незмонтований диск, ніж намір. Видалити їх — вручну, `rag ingest --source ID`.
8. `SIGTERM`/`SIGINT` скасовують прогін: job стає `error`, замок звільняється, наступний прогін доробить (ADR-008). `--ready-file PATH` отримує pid, коли опитування почалось, і видаляється на виході. Конфіги читаються на старті.

---

## 6. BM25, code-aware (`sparse/`)

### 6.1 Токенізація

1. Сирі токени — регулярка `\w+` (Unicode).
2. Для кожного токена `t` частини — розбиття за `_`, далі camelCase (тільки ASCII):
   `[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+`
3. Частин > 1: видати `lower(t)` (без стемінгу, «складений» терм), потім `stem(lower(p))` для кожної частини з довжиною ≥ 2 або з цифр.
4. Частина одна: видати `stem(lower(t))`, якщо довжина ≥ 2 або це число.
5. Стоп-слова (фіксований список NLTK english у `sparse/stopwords.py`, без залежності від `nltk`) видаляються **тільки як окремі слова** (п. 4, не частини ідентифікатора) і **тільки** в прозі (`doc_type ≠ code`) та в запитах. Якщо після видалення запит порожній, стоп-слова повертаються.
6. Стемер — `py_rust_stemmers.SnowballStemmer("english")`.
7. Індекс терма — `mmh3.hash(term, 0, signed=False)` (u32). Колізії допускаються.

### 6.2 Значення

- Документ: для кожного унікального терма `tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))`, де `dl` — кількість термів чанка (`embed_text`).
- Запит: `1.0` на кожен унікальний терм.
- IDF рахує Qdrant (`modifier: idf`).
- `indices` відсортовані за зростанням і унікальні.

### 6.3 Тестові вектори (обов'язково проходять точно)

| Вхід | Контекст | Терми (порядок не важливий) |
|---|---|---|
| `getUserById` | code | `getuserbyid`, `get`, `user`, `by`, `id` |
| `HTTPServerError` | code | `httpservererror`, `http`, `server`, `error` |
| `user_id` | code | `user_id`, `user`, `id` |
| `Running the tests` | prose | `run`, `test` |
| `the` | query | `the` (усі стоп-слова → повертаються) |

---

## 7. Model-server і HTTP-клієнти

### 7.1 Model-server (`model_server/`, `rag models`)

FastAPI. TEI-сумісний: клієнт без змін працює і зі справжнім TEI.

| Endpoint | Запит | Відповідь |
|---|---|---|
| `GET /health` | — | `200 {"status":"ok","embed_model":…,"rerank_model":…,"device":"cuda"}` (`"rerank_model": null`, якщо rerank вимкнено); `503`, поки моделі вантажаться |
| `POST /embed` | `{"inputs": str \| [str], "normalize": true, "truncate": true}` | `200 [[float, …], …]` |
| `POST /rerank` | `{"query": str, "texts": [str], "raw_scores": false, "truncate": true}` | `200 [{"index": int, "score": float}, …]` за спаданням `score` |

- Помилки у форматі TEI: `{"error": "…", "error_type": "Validation" | "Overloaded" | "Backend"}`. Коди: `413` — забагато входів або (за `truncate=false`) задовгий текст, `422` — валідація, `503` — не готовий.
- Ліміти: `max_batch_inputs` на `/embed`, `max_rerank_texts` на `/rerank`.
- `score` = `sigmoid(logit)` ∈ [0, 1], якщо не `raw_scores`.
- Qwen3: `SentenceTransformer(model, model_kwargs={"torch_dtype": float16}, tokenizer_kwargs={"padding_side": "left"})`, `max_seq_length = embed_max_seq_length`.
- Reranker: `CrossEncoder(model, max_length=rerank_max_length)` у fp16.
- **Сервер не додає інструкцію Qwen3.** TEI теж цього не робить, тому інструкція — справа клієнта (TS§7.2).
- GPU-виклики серіалізуються: окремий `asyncio.Lock` на кожну модель, обчислення в threadpool.
- Без CUDA сервер стартує на CPU з `WARNING` (для дебагу, не для роботи).
- `retrieval.rerank_enabled: false` (ADR-018): reranker не завантажується і його ваги не потрібні; `POST /rerank` → `503 {"error": "rerank disabled", "error_type": "Backend"}`. Для машини без GPU: на CPU rerank 30 × 256 токенів займає хвилини.

### 7.2 Клієнти (`providers/`)

- `httpx.AsyncClient`, таймаути з `models.timeout_s`, `retries` повтори з backoff `0.2 · 3^i` с тільки на помилки з'єднання та 5xx. Після цього — `ProviderUnavailable`.
- `embed_documents` ділить вхід на батчі `embed_batch_size` і зберігає порядок.
- `embed_query(q)` відправляє `f"Instruct: {query_instruction}\nQuery:{q}"` (формат з картки Qwen3-Embedding). Документи йдуть **без** інструкції.
- `rerank` повертає оцінки **в порядку входу** (не в порядку відповіді TEI).
- Тести — на `respx`, без мережі.

---

## 8. Qdrant (`store/`)

### 8.1 Колекція

```json
PUT /collections/kb_v1
{
  "vectors": {"dense": {"size": 1024, "distance": "Cosine",
                        "hnsw_config": {"m": 16, "ef_construct": 128}}},
  "sparse_vectors": {"bm25": {"modifier": "idf"}},
  "quantization_config": {"scalar": {"type": "int8", "always_ram": true}}
}
```

Payload-індекси (усі `keyword`): `source_id`, `doc_type`, `language`, `path`, `path_prefixes`, `doc_id`.

### 8.2 Фільтр за префіксом шляху

Keyword-індекс Qdrant шукає тільки точний збіг, тому в payload зберігаються всі префікси шляху:
```json
"path": "src/rag/retrieval/hybrid.py",
"path_prefixes": ["src", "src/rag", "src/rag/retrieval", "src/rag/retrieval/hybrid.py"]
```
`filters.path_prefix = "src/rag"` перетворюється на `{"key": "path_prefixes", "match": {"value": "src/rag"}}`. Інші фільтри — `match: {"any": [...]}`, усі через `must`.

### 8.3 Аліаси (blue-green)

```json
POST /collections/aliases
{"actions": [
  {"delete_alias": {"alias_name": "kb"}},
  {"create_alias": {"collection_name": "kb_v2", "alias_name": "kb"}}
]}
```
Обидві дії виконуються атомарно. Ім'я поточної колекції зберігається в `meta.collection`.

### 8.4 Запит

```json
POST /collections/kb/points/query
{
  "prefetch": [
    {"query": [0.01, …],                         "using": "dense", "limit": 50, "filter": {…}},
    {"query": {"indices": […], "values": […]},   "using": "bm25",  "limit": 50, "filter": {…}}
  ],
  "query": {"fusion": "rrf"},
  "limit": 50,
  "with_payload": true,
  "params": {"hnsw_ef": 128}
}
```
Фільтр дублюється в **кожен** `prefetch`. Режими `dense` і `bm25` — один запит без `prefetch` і `fusion`.

Upsert — батчами `upsert_batch`, `wait=true`.

---

## 9. Пошук (`retrieval/`)

### 9.1 Алгоритм

```python
async def search(req: SearchRequest, *, use_cache: bool = True) -> SearchResponse:
    q = normalize(req.query)              # strip, схлопнути пробіли, NFC; регістр НЕ змінюється
    ver = manifest.index_version()        # SQLite read-only, дешево
    if use_cache and (hit := await l2.get(ver, q, req)):
        return hit.with_(cache_hit=True)

    degraded = []
    dense = sparse = None
    if req.mode in ("hybrid", "dense"):
        try:
            dense = await embedder.embed_query(q)        # через L1
        except ProviderUnavailable:
            if req.mode == "dense":
                raise
            degraded.append("embedder_unavailable")      # hybrid → тільки bm25
    if req.mode in ("hybrid", "bm25"):
        sparse = bm25.encode_query(q)

    found = await store.search(StoreQuery(dense, sparse, req.filters, P.prefetch_limit, 2 * P.prefetch_limit))
    cands = sorted(found, key=lambda c: (-c.score, c.chunk_id))[:P.prefetch_limit]   # ADR-009

    reranked = False
    if req.rerank and cands and P.rerank_enabled:         # ADR-018: вимкнено — не збій, degraded порожній
        try:
            scores = await rerank(q, cands[:P.rerank_top_n])  # L3 MGET → рахувати тільки промахи
            cands = fuse(cands[:P.rerank_top_n], scores, P.rerank_weight)  # ADR-011
            reranked = True
        except ProviderUnavailable:
            degraded.append("reranker_unavailable")       # лишається порядок RRF

    hits = postprocess(cands, req, reranked)              # TS§9.2
    resp = SearchResponse(...)
    if use_cache and not degraded:                        # деградовані відповіді НЕ кешуються
        await l2.set(ver, q, req, resp)
    return resp
```

Пасаж для reranker — `embed_text`, обрізаний `TokenCounter.truncate` до `rerank_passage_tokens`.

`rerank_enabled: false` (ADR-018) вимикає етап rerank для всіх запитів, навіть з `rerank: true`: `reranked: false`, у `degraded` нічого не додається, відповідь кешується як звичайна. Ключ у секції `retrieval`, тому входить у `pipeline_version` (ADR-007). `rag status` і `list_sources` показують `rerank … disabled` без проби.

Порядок однозначний (ADR-009): RRF дає багато рівних балів, а їхній порядок Qdrant не фіксує. Тому сховище повертає всі злиті точки (RRF двох гілок по N — не більше 2N), рівні бали йдуть за `chunk_id`, і лише потім список обрізається до `prefetch_limit`. Зміна логіки пошуку — `PIPELINE_VERSION` = 2.

Злиття з reranker'ом (ADR-011): підсумковий бал кандидата = `w · rerank + (1 − w) · store / max(store)`, де `w = rerank_weight`, `store` — бал сховища (RRF або бал єдиної гілки), максимум — серед кандидатів, що пішли в reranker. Сортування за ним стабільне, далі йдуть тільки ці кандидати. `w = 1` — тільки reranker, як було до ADR-011. Сам reranker сильно піднімав тести й картки задач над кодом, який вони описують; злиття тримає порядок hybrid як опору. `PIPELINE_VERSION` = 3. `SearchHit.score` після rerank — цей підсумковий бал.

### 9.2 Пост-обробка

1. **Поріг:** якщо `reranked` і `min_rerank_score > 0`, кандидати з нижчою оцінкою reranker'а (не підсумковим балом ADR-011) відкидаються.
2. **Злиття сусідів** (`merge_adjacent`): кандидати одного `doc_id` з `chunk_index`, що відрізняються на 1, стають одним hit. `score = max`, `chunk_ids` — усі, рядки — об'єднання діапазонів, текст склеюється без перекриття: рядки `next.start_line..prev.end_line` беруться один раз.
3. **Ліміт на документ:** не більше `max_chunks_per_doc` hit'ів з одного `doc_id` (найкращі за `score`).
4. **top_k:** перші `req.top_k`, `rank` з 1.
5. **max_chars:** hit'и форматуються (TS§11.2) і додаються, поки сума ≤ `max_chars`. Решта відкидається, `truncated = true`. Якщо вже перший hit задовгий, його текст обрізається за межею рядка.

### 9.3 Деградація

| Збій | Поведінка | `degraded` |
|---|---|---|
| reranker недоступний або таймаут | порядок RRF, `reranked = false` | `reranker_unavailable` |
| embedder недоступний, `mode=hybrid` | тільки BM25 | `embedder_unavailable` |
| embedder недоступний, `mode=dense` | помилка tool | — |
| Qdrant недоступний | помилка tool | — |
| Redis недоступний | робота без кешу, повтор через `retry_after_s` | `cache_unavailable` |

### 9.4 Бюджет латентності (p95, без кешу, GPU 12 ГБ)

| Етап | Ціль |
|---|---|
| нормалізація + BM25-кодування | < 2 мс |
| embed запиту | ~20 мс |
| Qdrant hybrid | ~20 мс |
| rerank 30 × 256 | ≈ 440 мс (ADR-012; 40 × 512 — ≈ 680 мс, обмежено обчисленнями GPU) |
| пост-обробка + форматування | < 5 мс |
| **Разом** | **< 600 мс**; з L2-кешем — **< 20 мс**. Заміряно `rag eval` 2026-12-05 на вільному GPU: p95 519 мс, з кешем 0,7 мс |

---

## 10. Кеш (`cache/`)

| Рівень | Ключ | Значення |
|---|---|---|
| L1 | `emb:{embed_model}:{sha256(текст з інструкцією)}` | `float32` little-endian (`np.asarray(v, "<f4").tobytes()`) |
| L2 | `res:{index_version}:{sha256(canonical_json(q, filters, mode, top_k, rerank, max_chars, pipeline_ver))}` | `orjson` від `SearchResponse` без `cache_hit` і `took_ms` |
| L3 | `rr:{rerank_model}:{sha256(q)}:{sha256(пасаж)}` — пасаж, який оцінено (обрізаний `embed_text`, TS§9.1; ADR-007) | оцінка як ASCII-рядок (`repr(float)`) |

- `pipeline_ver = f"{PIPELINE_VERSION}:{sha1(canonical_json(налаштування пошуку))[:8]}"`, де налаштування пошуку — уся секція `retrieval` плюс `models.embed_model`, `models.rerank_model`, `models.query_instruction` і `qdrant.search_ef`: усе, від чого результат залежить під час запиту (ADR-007). `PIPELINE_VERSION` — константа в коді, її піднімають за кожної зміни логіки пошуку. Тоді зміна цих параметрів у `rag.yaml` сама інвалідовує L2.
- У ключі L2 `q` — нормалізований запит (TS§9.1). Списки фільтрів — множини: у ключ вони йдуть відсортованими й без повторів, тож `["code", "markdown"]` і `["markdown", "code"]` дають один ключ.
- Значення, яке не вдається прочитати (пошкоджене чи з іншої версії), — промах, а не помилка; свіже значення його перезаписує.
- L3 читається через `MGET`, пишеться через pipeline `SET … EX`.
- `redis.asyncio`, `socket_timeout_s`. Будь-яка помилка Redis — лог `WARNING`, кеш вимикається на `retry_after_s` (запобіжник), запит іде далі.
- Кеш не прокидає винятків назовні.

---

## 11. MCP-сервер (`mcp_server/`, `rag serve`)

### 11.1 Tools

Описи tools — англійською (їх читає модель). Вхідні схеми генеруються з pydantic.

| Tool | Вхід | Вихід |
|---|---|---|
| `search` | `SearchRequest` (TS§3.2) | текст (TS§11.2) + `structuredContent` = `SearchResponse` |
| `get_chunk` | `chunk_id`, `neighbors: 0..3 = 0` | чанк і сусіди за `chunk_index`, той самий формат |
| `get_document` | `doc_id` **або** (`source_id`?, `path`), `start_line?`, `end_line?` | текст з `doc_text`, ≤ 2000 рядків за виклик; `truncated` і `next_start_line` |
| `list_sources` | — | джерела: id, kind, документів ok/error, чанків, останній `indexed_at`; глобально: `index_version`, `collection`, стан сервісів, останні jobs |
| `reindex` | `source_id?`, `path?` | `job_id`; реєструється тільки якщо `mcp.allow_reindex: true`; одночасно — одна задача |

`get_document` читає **тільки** `doc_text` з `state.db` і ніколи не відкриває довільний шлях на диску. Якщо `path` збігається в кількох джерелах — помилка зі списком `source_id`.

Опис `search` для моделі (орієнтир):
> Hybrid (BM25 + dense) search over indexed code, technical docs and shared agent memory. Returns ranked passages with exact references (path:lines, page, section). Narrow results with filters: doc_type, source_id, language, path_prefix. Use get_chunk with neighbors to expand context.

### 11.2 Текстовий формат

```
[1] src/rag/retrieval/hybrid.py:L40-88 · code/python · HybridRetriever.search · 0.91
<текст>
---
[2] docs/ARCHITECTURE.md § Retrieval > Fusion · markdown · 0.84
<текст>
---
[3] manuals/qdrant.pdf p.12-13 § Hybrid Queries · pdf · 0.77
<текст>

(mode=hybrid · reranked · index v17 · 212 ms)
```

- Посилання: `code`, `markdown`, `memory` → `path:L{start}-{end}`; `pdf` → `path p.{page_start}-{page_end}`; `html`, `docx` → `path`. Далі ` § breadcrumbs`, якщо вони є.
- Поля без значень пропускаються разом із ` · `.
- `degraded` дописується в нижній рядок: `⚠ reranker unavailable — results not reranked`.
- Порожній результат — `No results.` з активними фільтрами.

### 11.3 Безпека і помилки

- Bind тільки `127.0.0.1`. Інша адреса — відмова стартувати, якщо немає `--allow-remote`.
- Якщо задано `RAG_MCP_TOKEN`: заголовок `Authorization: Bearer …` обов'язковий, порівняння через `hmac.compare_digest`, інакше `401`.
- Помилки tool — `isError: true` з коротким повідомленням без stack trace. Stack trace іде в лог.
- Текст запитів логується тільки на рівні `DEBUG`.

### 11.4 Підключення клієнтів

Будь-який MCP-клієнт зі streamable HTTP підключається до `http://127.0.0.1:8765/mcp`. Зазвичай запис має вигляд `{"rag": {"type": "http", "url": "http://127.0.0.1:8765/mcp"}}`; назва файлу і обгортка (`mcpServers`, `servers`, …) залежать від клієнта. Файли конфігурації клієнтів у git не комітяться.

### 11.5 REST API документів (`api/`, ADR-014)

Для автоматизації (n8n): керування документами джерел і їхній статус. Вмикається `api.enabled: true`.

- **Де.** Маршрути `/api/...` на порту й адресі MCP. Диспетчер шляхів віддає `/api` і все під ним застосунку FastAPI, решту (і lifespan) — MCP.
- **Доступ.**
  - Кожен маршрут вимагає `Authorization: Bearer <токен API>`.
  - Токен окремий від `RAG_MCP_TOKEN` і має з ним не збігатися.
  - Файл токена мусить мати права `600`, сам токен — щонайменше 16 символів.
  - Без токена `rag serve` з увімкненим API не стартує.
  - Опис відкритий: `/api/openapi.json`, `/api/docs`.
- **Помилки.** `{"error": {"code", "message"}}`:
  - `invalid_path` — 400, шлях документа виходить за джерело (нижче);
  - `invalid_cursor` — 400, курсор не виданий цим API;
  - `write_not_allowed` — 403, джерело не має `api.write: true`;
  - `delete_not_allowed` — 403, джерело має `api.delete: never`;
  - `path_conflict` — 409, на місці папки файл або навпаки;
  - `not_failed` — 409, повторити можна тільки документ, індексація якого впала;
  - `version_unavailable` — 409, байтів версії в архіві вже немає або вони пошкоджені (sha256 не збігається, на їхньому місці посилання);
  - `changed_since_confirmation` — 409, документ змінився після підсумку видалення; нічого не видалено, підтвердження скасовано;
  - `not_pending` — 409, видалення вже виконане чи скасоване;
  - `expired` — 410, строк підтвердження минув;
  - `locked` — 423, документ заблоковано (у масовому видаленні — названо всі заблоковані);
  - `precondition_failed` — 412, не виконано `If-Match` / `If-None-Match`; заголовок `ETag` — поточний файл;
  - `too_large` — 413, більше за `max_file_bytes` джерела;
  - `unsupported_type` — 415, не те розширення або двійкові байти в текстовому документі;
  - `not_indexable` — 422, джерело не індексувало б цей шлях (`include` / `exclude`);
  - `invalid_callback` — 422, `callback_url` не можна прийняти (нижче); повідомлення каже чому;
  - `unauthorized` — 401;
  - `not_found` — 404, також невідоме джерело;
  - `method_not_allowed` — 405;
  - `invalid_request` — 422, параметри не проходять перевірку;
  - `unavailable` — 503: manifest чи `api.db` не читаються, папки джерела немає (диск не змонтовано), помилка диска.
- **Журнал.** Кожен запит, що щось змінює, і кожна відмова (статус ≥ 400) пишуться в `audit`: час, метод, шлях, статус, `User-Agent`, адреса клієнта, `operation_id`.
  Кожен видалений документ — окремий запис: метод `DELETE`, шлях документа, статус 200, клієнт запиту, що виконав видалення, і `detail` з номером його версії в архіві.
  Версію, строк якої минув, `rag serve` видаляє сам і пише запис з методом `EXPIRE`, шляхом документа, статусом 200, клієнтом `rag serve` і `detail`: чи прибрано байти з архіву, чи вони ще потрібні іншій версії.
  Колбек, від якого `rag serve` відмовився, — запис з методом `CALLBACK`, шляхом `/api/operations/{id}`, статусом відповіді вебхука (0 — відповіді не було), клієнтом `rag serve` і `detail`: хост, скільки спроб, остання помилка.
- **Стан.** `data/api.db` (SQLite, WAL, `meta.schema_version`, міграції по черзі):
  - `operations` (`op_id`, `kind`, `source_id`, `path`, `status`, час, `content_hash`, `detail_json`, `error`). Статуси: `written → indexing → done | failed`, для видалень з підтвердженням `awaiting_confirmation → … | expired | cancelled`;
  - `versions` (схема 2): версії, які API замінив: джерело, шлях, sha256, розмір, mtime, коли заархівовано, до коли зберігається (`api.archive_days`), причина, `op_id`. Самі байти — у `data/archive/<перші 2 символи sha256>/<sha256>`, однакові зберігаються один раз;
  - `locks` (схема 3): заблоковані документи — джерело, шлях, з якого часу;
  - `callbacks` (схема 4): адреса колбека операції, стан доставки (`pending`, `delivered`, `failed`), кількість спроб, час наступної, остання помилка;
  - `audit`.

  Manifest API тільки читає.
- **Хто індексує.** API лише пише файли в джерела з `api.write: true`, індексує їх `rag watch` (TS§5.6).
- **Шлях документа** — відносно кореня джерела, як у TS§4: POSIX, NFC, порожні сегменти й `.` відкидаються. Відмова `invalid_path`:
  - абсолютний шлях;
  - сегмент `..` (також закодований `%2E%2E`);
  - керівний символ (`%00`, перенос рядка);
  - символьне посилання на будь-якому рівні: API за ним не ходить;
  - задовга назва.
- **Статус документа** — файл джерела порівнюється з manifest так само, як план ingest (TS§5.5):

  | Статус | Коли |
  |---|---|
  | `indexed` | manifest має цей вміст: ті самі mtime і розмір або той самий sha256 |
  | `pending` | `rag watch` ще не проіндексував: новий чи змінений файл; файл, що впав і змінився після останнього прогону ingest; документ, файлу якого вже немає або який більше не індексується |
  | `error` | останній прогін ingest упав на цьому файлі, і файл відтоді не змінився |
  | `skipped` | файл є, але джерело його не індексує (`skip_reason` з TS§5.1) |
  | `missing` | немає ні файлу, ні документа |

  «Змінився після прогону» — mtime файлу пізніший за кінець останнього job (або його початок, поки він іде) плюс 1 с: час у `jobs` має цілі секунди. Документи джерела, якого вже немає в `sources.yaml`, беруться тільки з manifest (`indexed` чи `error`, без файлу).
- **Поля документа:**
  - `source`, `path`, `status`;
  - `content_hash` — sha256 файлу на диску, він же `ETag`. У списку — коли його знає manifest або файл змінився; для одного документа — завжди, якщо файл є й індексується;
  - `size`, `modified_at` — файлу;
  - `doc_type`;
  - `in_index` — пошук зараз може повернути якусь версію документа;
  - `chunks`;
  - `indexed_at` — версії в індексі;
  - `error` — чому впав останній ingest (для `indexed` — попередження завантажувача);
  - `skip_reason`.
- **Сторінки.** `limit` 1…1000, за замовчуванням 100.
  - Документи впорядковані за джерелом і шляхом. `next_cursor` передається як `cursor` з тими самими фільтрами; `null` — остання сторінка. `total` — скільки документів проходить фільтри.
  - Журнал — від старих до нових. `next_cursor` — позиція після повернутих записів: з ним же наступний запит отримає тільки нові (опитування з n8n). `more` — чи є вже записи далі.
- **Запис.** `PUT` кладе тіло запиту у файл джерела:
  - тільки джерела з `api.write: true`; розширення `.md .txt .rst .html .htm .pdf .docx`; не більше `max_file_bytes` джерела (`Content-Length` перевіряється до читання тіла, потік обривається на межі); шлях, який джерело індексує;
  - кожна папка на шляху відкривається без переходу за символьним посиланням; відсутні папки створюються, корінь джерела — ні;
  - атомарно: тимчасовий файл `.rag-part-<hex>` (його не читає жоден завантажувач) поруч, fsync, перейменування, fsync папки;
  - файл, що замінюється, спершу копіюється в архів (`versions`); ті самі байти — нічого не змінюється;
  - один запис за раз; `If-Match: "<sha256>"` або `*` — файл має бути саме таким, `If-None-Match: *` — тільки створити.
- **Операції.** Запис чи повтор відповідає `202` з операцією (`X-Operation-Id`, `Location`) і далі стежить за manifest:

  | Статус | Коли |
  |---|---|
  | `written` | файл записано, `rag watch` його ще не взяв; `waiting_for` каже, чи `watch` працює |
  | `indexing` | іде прогін ingest, що почався після запису |
  | `done` | manifest має ці байти |
  | `failed` | останній прогін упав на цих байтах (`error`) або джерело пропускає файл. Збій сервісу (model-server, Qdrant) чи недописаний запис — не `failed`: `rag watch` повторить прогін сам, операція лишається незавершеною, а в `error` — причина останньої спроби |
  | `cancelled` | файл змінився ще раз чи зник до індексації |

  `?wait=N` тримає відповідь, доки операція не закінчиться, але не довше `api.max_wait_s`; стан перевіряється щосекунди.
- **Повтор.** `rag watch` не бере документ, що впав, доки файл не зміниться (ADR-013). `retry` ставить mtime файлу пізніше за останній прогін (вміст не змінюється), тож документ знову `pending`.
- **Нова версія поруч** (`PUT …/{new}?replaces={old}`, операція `replace`):
  - `old` — файл того самого джерела, який API може змінювати (ті самі перевірки, що й для запису); його немає — 404, той самий шлях, що й `new`, — 422 `invalid_request`;
  - спершу записується й індексується `new`; `old` лишається на місці й у пошуку;
  - коли `new` проіндексовано, `old` копіюється в архів (версія з причиною `replaced`), видаляється з джерела, а `rag watch` прибирає його з індексу. Тоді операція `done`;
  - якщо `new` впав (`failed`) чи змінився ще раз (`cancelled`) — `old` не чіпається;
  - якщо `old` змінили після запиту — він лишається, операція `failed` з поясненням в `error`; якщо `old` уже зник — `done`, `detail.old: "gone"`;
  - `detail`: `replaces`, `replaces_hash` (sha256 `old` на час запиту), `old: "archived" | "gone"`.
- **Архів.** Версії зберігаються `api.archive_days` днів (`expires_at`). `rag serve` у фоні:
  - кожні 5 с доводить незавершені операції, тож заміна закінчується, навіть якщо її ніхто не опитує;
  - при старті й далі щогодини видаляє версії, строк яких минув; байти з архіву — тільки коли їх не потребує жодна інша версія.
- **Відновлення** (`POST …/restore`, тіло `{"version": N}`, операція `restore`) — запис байтів версії назад як звичайний `PUT`: поточний файл іде в архів, `rag watch` індексує відновлений, приймаються `If-Match` і `?wait=`. Байти з архіву перевіряються за sha256; документ, замінений через `replaces`, відновлюється поруч зі своїм наступником. Версії немає або вона іншого документа — 404; байтів немає — 409 `version_unavailable`; версія більша за `max_file_bytes` — 413. `version` — тільки ціле число ≥ 1.
- **Видалення** (операція `delete`) — тільки в джерелах з `api.write: true` і не з `api.delete: never` (403):
  - документ — файл, який джерело індексує; кожен спершу копіюється в архів (версія з причиною `deleted`, `api.archive_days` днів, повертається через `restore`), потім видаляється з джерела;
  - одразу після цього `rag serve` сам знімає документи з індексу: ingest лише цього файла чи папки (видалених файлів немає — нічого не вантажиться й не рахуються ембединги). Тому захист `rag watch` від порожнього джерела (TS§5.6) не заважає видалити ціле джерело, але й далі ловить незмонтований диск. Ingest зайнятий чи сервіс не відповідає — операція лишається `indexing` з причиною в `error`, `rag serve` повторює кожні 5 с; `done` — manifest більше не має цих документів;
  - один документ (`DELETE …/{path}`): `api.delete: allow` — одразу, `confirm` — через підтвердження; файла немає — 404; приймає `If-Match`;
  - масове (`DELETE /api/documents?source=&prefix=`, без `prefix` — усе джерело) — завжди через підтвердження; документів немає — 404.
- **Підтвердження.** Перший запит нічого не видаляє: операція `awaiting_confirmation`, відповідь — підсумок (`confirmation_id`, `total`, перші 1000 документів з sha256 і розміром, `expires_at`), заголовок `Location: /api/confirmations/{id}`:
  - `POST /api/confirmations/{id}` виконує протягом 10 хв (600 с), пізніше — 410 `expired`; `GET` — переглянути, `DELETE` — скасувати;
  - виконання перевіряє все ще раз: заблокований документ — 423, документ змінився після підсумку — 409 `changed_since_confirmation`. Тоді не видаляється нічого, підтвердження скасовується, треба просити знову;
  - нові файли, що з'явилися в папці після підсумку, не видаляються; файл, змінений в останню мить, лишається (`detail.kept`).
- **Блокування** (`POST` / `DELETE …/{path}/lock`) — тільки наявний файл (інакше 404; папка — 409 `path_conflict`, як і для `PUT`). Заблокований документ не змінюється й не видаляється: `PUT`, `?replaces=` (нова чи стара), `restore`, `DELETE` одного й масове — 423 `locked`. Стару версію, заблоковану вже після запиту `replaces`, заміна не чіпає: операція `failed`. Поле документа `locked` показує блокування.
- **Колбеки** (ADR-015). `PUT` (і `?replaces=`), `retry`, `restore`, `DELETE` одного й масове приймають `?callback_url=`: коли операція закінчиться (`done`, `failed`, `expired`, `cancelled`), `rag serve` надішле туди `POST` з нею:
  - адреса — `http` чи `https`, до 2048 символів, без пробілів, без користувача й пароля, хост — зі списку `api.callbacks.allow` (без регістру); `rag serve` має `RAG_API_CALLBACK_SECRET`. Інакше — 422 `invalid_callback`, і нічого не змінюється. Адреса задається, коли операцію створено; `POST /api/confirmations/{id}` її не змінює. `lock` / `unlock` колбеків не мають;
  - тіло — JSON операції, як `GET /api/operations/{id}`, без поля `callback`, плюс `event: "operation.finished"` і `attempt` (1…4). Заголовки: `X-RAG-Event`, `X-RAG-Operation-Id`, `X-RAG-Timestamp` (Unix-час у секундах), `X-RAG-Signature: sha256=<hex>` — HMAC-SHA256 від `<timestamp>.<тіло>` із секретом. Вебхук перевіряє підпис і свіжість часу;
  - доставлено — відповідь `2xx`. Немає відповіді, тайм-аут (10 с), `408`, `429`, `5xx` — ще до трьох спроб через 5 с, 30 с і 120 с. Інша відповідь, зокрема перенаправлення (за ним `rag serve` не йде), — відмова одразу. Від колбека, що так і не дійшов, відмовляються: запис у журналі, статус операції не змінюється;
  - `rag serve` перевіряє колбеки кожні 5 с разом з операціями; стан доставки — в `api.db`, тож недоставлене надсилається й після перезапуску. Перед кожною спробою адреса перевіряється знову: без секрету чи з хостом, якого вже немає в списку, — відмова без запиту;
  - поле операції `callback`: `url`, `status` (`pending`, `delivered`, `failed`), `attempts`, `next_attempt_at`, `last_error`; `null`, якщо колбека не просили.
- **Без блокування пошуку.** Маршрути документів сканують джерела й рахують хеші в пулі потоків, а не в циклі подій, який обслуговує й MCP.

| Маршрут | Відповідь |
|---|---|
| `GET /api/status` | `index_version`, `collection`, стан сервісів, `watch` (`running`/`stopped`, pid з `data/run/watch.ready`), останній job, `operations_pending` |
| `GET /api/sources` | для кожного джерела: `kind`, `configured`, `path`, `write`, `delete`, документи ok/error, фрагменти, останній `indexed_at`; джерела, яких уже немає в `sources.yaml`, — з `configured: false` |
| `GET /api/documents?source=&prefix=&status=&limit=&cursor=` | сторінка документів зі статусами, `total`, `next_cursor`. `prefix` — папка чи файл (`docs` не збігається з `docsx/…`). `status` можна повторювати; без нього — усі, крім `skipped`. Невідоме `source` — 404 |
| `GET /api/documents/{source}/{path}` | один документ (поля вище) і заголовок `ETag: "<sha256 файлу>"`, якщо файл є й індексується. Неіснуючий шлях у відомому джерелі — 200 зі статусом `missing` |
| `GET /api/audit?since=&cursor=&limit=` | записи журналу: `id`, `at`, `method`, `path`, `status`, `client`, `remote`, `operation_id`, `detail`. `since` — ISO-8601 включно, без поясу — UTC; `cursor` — `next_cursor` попередньої відповіді |
| `PUT /api/documents/{source}/{path}?wait=&replaces=` | тіло — байти файлу; заголовки `If-Match` / `If-None-Match`. `202`: операція `write` (`detail`: `size`, `created`, `unchanged`), з `replaces` — `replace` (вище), заголовки `X-Operation-Id`, `Location`, `ETag` нового файлу |
| `POST /api/documents/{source}/{path}/retry?wait=` | повторити документ зі статусом `error` у джерелі з `api.write`. `202`: операція `retry` |
| `GET /api/documents/{source}/{path}/history` | версії документа в архіві, новіші першими: `version`, `content_hash`, `size`, `modified_at`, `archived_at`, `expires_at`, `reason` (`overwritten`, `replaced`), `operation_id`, `replaced_by` (`path` і `content_hash` того, що операція записала замість версії). Версій немає — порожній список |
| `POST /api/documents/{source}/{path}/restore?wait=` | тіло `{"version": N}`; заголовок `If-Match`. `202`: операція `restore` (`detail.version`), заголовки як у `PUT` |
| `DELETE /api/documents/{source}/{path}?wait=` | видалити документ; заголовок `If-Match`. `202`: операція `delete` — `awaiting_confirmation` (`api.delete: confirm`) або `indexing` / `done` (`allow`) |
| `DELETE /api/documents?source=&prefix=` | масове видалення: `202`, підсумок і `confirmation_id`, нічого не видалено |
| `GET /api/confirmations/{id}` | підсумок видалення і його статус |
| `POST /api/confirmations/{id}?wait=` | виконати видалення. `202`: операція `delete` (`detail`: `removed`, `gone`, `kept`) |
| `DELETE /api/confirmations/{id}` | скасувати видалення, що чекає |
| `POST` / `DELETE /api/documents/{source}/{path}/lock` | заблокувати / розблокувати: `source`, `path`, `locked`, `locked_at` |
| `GET /api/operations/{id}?wait=` | операція: `operation_id`, `kind`, `source`, `path`, `status`, `finished`, `content_hash`, `created_at`, `updated_at`, `error`, `waiting_for`, `detail`, `callback` (`null`, якщо колбека не просили). Невідомий id — 404 |
| `GET /api/operations?since=&status=&cursor=&limit=` | операції від старих до нових, сторінками й курсором, як журнал. `status` можна повторювати; незавершені оновлюються з manifest перед відповіддю |

Код TOTP для підтвердження й розблокування додає задача T-308.

---

## 12. CLI (`cli.py`, `typer`)

```
rag ingest [--source ID]... [--path PATH] [--full | --rebuild] [--dry-run]
rag search QUERY [--top-k N] [--mode hybrid|dense|bm25] [--no-rerank]
                 [--doc-type T]... [--source ID]... [--language L]... [--path-prefix P] [--json] [--no-cache]
rag status        # джерела (і ті, що прибрані з sources.yaml), документи, помилки, index_version, дрейф avgdl, стан сервісів
rag eval --dataset FILE [--modes bm25,dense,hybrid,hybrid+rerank] [--k 10] [--out eval/reports/]
rag serve         # MCP-сервер
rag watch [--ready-file PATH]   # авто-переіндексація (TS§5.6)
rag api-token [--rotate]        # токен REST API: створити (файл 600) і показати (TS§11.5)
rag models        # model-server (потрібна група `models`)
```

Exit codes: `0` — ок, `1` — помилка, `2` — неправильні аргументи, `3` — ingest частково з помилками.
`rag search` друкує той самий текст, що й MCP; з `--json` — `SearchResponse`.

---

## 13. Процеси і Makefile

### 13.1 `scripts/proc.sh {start|stop|status} {qdrant|redis|models|mcp|watch|all}`

- Фон через `nohup`, pid у `data/run/{name}.pid`, лог у `data/run/{name}.log`.
- `start` ідемпотентний: живий pid → нічого не робити. Мертвий pid-файл видаляється.
- `start` чекає на health до 60 с (моделі — до 180 с), інакше exit 1 з хвостом логу:

| Процес | Команда | Health |
|---|---|---|
| qdrant | `tools/qdrant --config-path config/qdrant.yaml` | `GET :6333/readyz` |
| redis | `redis-server config/redis.conf` | `redis-cli -p 6380 ping` → `PONG` |
| models | `uv run rag models` | `GET :8081/health` → 200 |
| mcp | `uv run rag serve` | TCP-з'єднання з `:8765` |
| watch | `rag watch --ready-file data/run/watch.ready` | pid процесу записано в `watch.ready` (порту немає) |

- `stop`: `SIGTERM`, через 10 с — `SIGKILL`, зворотний порядок (watch → mcp → models → redis → qdrant).

`config/qdrant.yaml`:
```yaml
storage: {storage_path: ./data/qdrant/storage, snapshots_path: ./data/qdrant/snapshots}
service: {host: 127.0.0.1, http_port: 6333, grpc_port: 6334}
telemetry_disabled: true
```

`config/redis.conf`:
```
port 6380
bind 127.0.0.1
protected-mode yes
maxmemory 512mb
maxmemory-policy allkeys-lru
save ""
appendonly no
dir ./data/redis
```

### 13.2 Цілі Makefile

| Ціль | Що робить |
|---|---|
| `up` / `down` / `status` | `proc.sh start/stop/status all` |
| `check` | `ruff check` + `ruff format --check` + `pyright` + `pytest -m "not integration and not slow"` |
| `fmt` | `ruff format` + `ruff check --fix` |
| `test` | усі unit-тести |
| `test-integration` | `pytest -m integration` (потрібен `make up`) |
| `eval` | `rag eval --dataset eval/datasets/rag_system.jsonl` |
| `serve` / `models` / `watch` | запуск на передньому плані (для дебагу) |

---

## 14. Логування

- Стандартний `logging`, формат `%(asctime)s %(levelname)s %(name)s: %(message)s`, рівень з `log_level`.
- Логгер на модуль: `logging.getLogger(__name__)`. `print` у `src/` заборонений (CLI виводить через `typer.echo`).
- Ingest: один рядок `INFO` на документ з помилкою, підсумок — на `INFO`.
- Пошук: `took_ms`, `mode`, `reranked`, `degraded`, `cache_hit` — `INFO`. Текст запиту — тільки `DEBUG`.

---

## 15. Тести

```
tests/
├── unit/<модуль>/test_*.py       # фейки, без мережі, без GPU, без сервісів
├── integration/test_*.py         # @pytest.mark.integration, потрібен `make up`
└── fixtures/corpus/
    ├── repo/                     # маленький репо: python, ts, go, .gitignore, мініфікований js
    ├── docs/                     # md з вкладеними заголовками, html з nav/footer, pdf на 2 сторінки, docx
    └── memory/                   # md з frontmatter і розділами ##
```

- `pytest-asyncio` з `asyncio_mode = "auto"`. Маркери: `integration`, `slow`.
- Unit-тести не ходять у мережу (HTTP — тільки `respx`).
- Бінарні фікстури (pdf, docx) комітяться, кожна < 100 КБ. Скрипт генерації лежить поруч.
- Якщо `AsyncQdrantClient(":memory:")` не підтримує `modifier: idf` або `fusion: rrf` (перевіряється в T-003), тести store і retrieval з цією функціональністю стають integration-тестами.
- **Golden-тести:** вектори TS§6.3, інваріанти TS§3.1 і TS§5.3, формат TS§11.2 (снапшот).

---

## 16. Стиль коду

- `ruff`: `line-length = 100`, `target-version = "py312"`, правила `E, F, W, I, B, UP, SIM, RUF, ASYNC`.
- `pyright`: `standard` для всього, `strict` для `src/rag/core/`.
- Type hints скрізь. Публічні функції й класи мають docstring англійською.
- I/O — async (`httpx`, `redis.asyncio`, `AsyncQdrantClient`). CPU-важке (парсинг PDF, tree-sitter) у async-коді — через `asyncio.to_thread`.
- Глобальний стан — тільки завантажений конфіг. Залежності передаються явно (конструктор), щоб у тестах підставлялися фейки.
- Код, коментарі, коміти — англійською. Коміти: `T-xxx: <imperative summary>`.

---

## 17. Рішення TECH_SPEC, яких немає в ARCHITECTURE.md (погоджено 2026-11-23)

| # | Рішення | Чому | Де |
|---|---|---|---|
| 1 | Фільтр `path_prefix` через масив `path_prefixes` у payload | keyword-індекс Qdrant не вміє пошук за префіксом | TS§8.2, A§4.4 |
| 2 | Нормалізований текст документів у `state.db` (`doc_text`); `get_document` читає тільки звідти | безпечно (MCP не відкриває довільні шляхи), працює для PDF/DOCX, потрібно для злиття сусідів | TS§5.4, TS§11.1 |
| 3 | У ключі L2 є `max_chars` і хеш конфігу пошуку; деградовані відповіді не кешуються | від `max_chars` залежить відповідь; інакше збій reranker'а «застигав» би в кеші на 24 год | TS§10 |
| 4 | Інструкцію Qwen3 додає клієнт; окремі `embed_url` і `rerank_url` | TEI не додає інструкцію і тримає одну модель на інстанс | TS§7 |
| 5 | Оновлення документа = upsert з перезаписом + видалення хвоста | документ не зникає з пошуку посеред переіндексації | TS§5.5 |
| 6 | `chunk.text` — завжди суцільний діапазон рядків нормалізованого тексту (для всіх типів) | одна схема посилань, злиття сусідів, `get_document` за рядками | TS§3.1 |
| 7 | Reranker бачить перші 256 токенів пасажу при чанках коду до 1000 | швидкість; 512 і 1000 порівняно в T-202: якість не краща, латентність вища (ADR-012) | TS§9.1 |
| 8 | `embed_max_seq_length = 1280` | обмежує VRAM на батчах документів | TS§7.1 |
| 9 | Стоп-слова видаляються тільки як окремі слова в прозі й запитах | `by` у `getUserById` має лишитися | TS§6.1 |
| 10 | Двопрохідний `avgdl` на першому та `--full` прогоні | інакше перший батч кодується з невідомим `avgdl` | TS§5.5 |
