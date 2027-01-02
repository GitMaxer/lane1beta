# GOA-Yellow — привязка жёсткой оценки материального объёма ссылок к stock ABI

## Реальный пробел

В исходном текущем GOA-yellow формула `NativeInventoryQuote` (R=3, nested 19L, external L+S, recursive 20L+S) корректна только для ранее проверенного stock call graph. Точное имя/тип класса `NativeKnowledgeCore` или `CoordinateView` не доказывает неизменность реализации этих методов при обновлении upstream. Замена stock `pages` на обёртку с двойной материализацией или изменение `plan_role_read` могло сделать hard cap невалидным, при неизменных capacity/owner/version. Это риск интеграции, а не утверждение о реальном stock нарушении текущей версии.

## Узкая защитная реализация

`native_inventory_abi.py::NativeInventoryABI` используется только при явном `max_page_references` во всех трёх уже существующих guard/admission. Пины exact текущих файлов (SHA256):
* native_knowledge_core.py — ffc50b78098bac4bec36b0c4b31872f734acae64e7238c61de94fa5cec8b15dd
* native_knowledge_coordinates.py — 9d786174c8b97adf3182226557b23e0abfdc5da736d8843053f8bef605d1f439
* native_knowledge_port.py — 4b5602dd544b60ffa30dc7e12c7f64e6419ecd99a65ad696faa374da41e373e9

Проверяет исходные bytes до допуска и в начале каждого issue/consume/admit; при первичной проверке компилирует точные bytes в current Python/optimization mode (без исполнения), сравнивает code objects фактически загруженных counted functions и непосредственных geometry/property helper functions. Затем перед/после внешней проверки текущего cut и перед очередным stock планированием сверяет текущие class/module/function/code identities, прямые imported stock aliases и отсутствие instance monkeypatch coordinate methods. Дешёвая O(1) проверка `type(bank._pages) is dict` и `len(bank._pages) <= bank.capacity` не перечисляет записи. Не материализует pages, не сканирует состояние и не создаёт граф/источник/родную геометрию.

При смене исходников (даже комментария) hard cap явно не поддерживается до обновлённого независимого анализа полного нового call graph, формулы и pin manifest. Exact source-only distribution требуется; sourceless package hard cap отказывает. Опциональный cap per pass (issue и consume повторная квалификация) остался прежним. Прямой вызов `quote_native_inventory` по размеру и случай без hard cap остаются арифметической диагностикой текущего pinned stock call graph, не runtime ABI-аттестацией. No-cap legacy paths не меняются. Три stock runtime files не редактировались.

Это cooperative in-process contract при независимо сериализованном paused owner, не sandbox, не защита от злонамеренного Python, который подменяет/interposes сторонние функции и восстанавливает их между проверками. Нет гарантии атомарного TOCTOU. Trusted stock acquired Page types/invariants still apply; ни CPU/sort/hash/geometry time, ни ATP, ни external callback work здесь не учитываются. Extra source hashing/compile/provenance validation is outside page-reference cap; no runtime speedup claimed. Источник / текущий физический receipt / право выполнения по-прежнему отдельные границы.

## Результат

Тот же exact pinned U16, actual stock coordinate API на детерминированных detached acquisition fixtures, без активации/новых физических тиков:
* 9/9 focused tests, +6 subtests. Instrumentation changed from monkeypatched pages getter to Python profiler observing actual unchanged function, since monkeypatch itself is now correctly refused by hard-cap guard.
* Nested 95 getter calls/475 page references (5 leaves); external 6/30 (5 leaves +1 selected source); recursive 42/84 (2 leaves +2 selected). Previous exact measured formula preserved. cap−1 refused before 0 own stock getter calls; exact cap success.
* New tests refuse before any own pages getter: all three adapters with substituted page getter (extra unquoted scan), changed plan_role_read, lanes, CoordinateView._page; source path with one changed source line (both new guard and existing guard before issue); same existing function replaced __code__, changed function after issue before consume; instance method override; cut callback changing stock validate before lookup; declared bank capacity exceeded by actual dict cardinality (explicit corrupted fixture). No hard cap: legacy diagnostic remains possible; unmodified exact source after negative control remains valid.
* Broader regression panel 27 passed, 1 opt-in stock test skipped, 68 subtests passed. No raw private data or stock/runtime/other branch writes.

Frozen files in abi_review package: native_inventory_abi.py, nested_handoff.py, source_association.py, recursive_source_association.py, test_native_inventory_quote.py, test_native_inventory_abi.py. Existing source and tests outside these files unchanged.
