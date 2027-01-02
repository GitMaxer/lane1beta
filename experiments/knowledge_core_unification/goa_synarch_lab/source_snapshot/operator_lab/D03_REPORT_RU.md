# D03 — adversarial audit и компактный handoff
Независимый локальный аудит D01/D02, не новый алгоритм/benchmark. До исправления воспроизведены четыре дефекта (D03_BEFORE.md):
1. Положительный проверяющий свидетельства принимал Outcome с поддельным execution_permitted=True. Теперь отвергает и execution, и authority-write флаги.
2. При states=0 клика возвращала пустую группу под меткой bounded_observed_pairwise. Теперь unresolved/no_group_before_cap. Одиночный узел при достаточном поиске имеет вакуумную pairwise compatibility; это не подтверждение отношения с другим узлом.
3. Исключение RuntimeError внешнего sensor callback выходило из dispatch. Теперь sensor_error журналируется без сообщения исключения, фактически вызванные измерения учитываются, предыдущие локальные предложения остаются доступными, незавершённая пара не принимается. Не повторяем запрос без явного решения.
4. Malformed ProposedPair.observations=() вызывал ошибку verifier вместо отказа. Теперь формат/тип/длина/strict integer status/source/epoch/case/version/role проверяются до использования; дубликаты pairs, два одинаковых/aliased source roots, forged identity/context/epoch, bool вместо int отвергаются. Mutable proposal inventory также не принимается.

D02 adapter теперь на каждом вызове проверяет локальные pinned files, явно проверяет тип CountRequest/PatternIntent перед обращением к полям. Эта проверка целостности артефакта находится вне Yellow logical-work ledger. Git blob pin/локальный manifest и upstream core executable pin проверены; это не cryptographic authentication внешнего сервиса и не защита от злонамеренного переписывания самого доверенного manifest/процесса.

## Проверенные границы
- Пустой и отсутствующий context/slot → unknown/empty observed_slot, не negative. Typed fixed path с отсутствующим звеном → unknown; противоречивое звено не используется. При нехватке полного indexed slot budget → unresolved. Функциональный clash не скрывается запросом на один endpoint.
- Два разных row IDs одного источника: одна observed value с обоими IDs; не два независимых доказательства. Потеря ID ломает witness. В D02 дублирование positive observation не дублирует конечное присваивание; полный список свидетельств сохраняется.
- Group receipt независимо проверяет членство известных, неизвестных и proposal edges, а не утверждает максимум. У короткого bounded singleton membership корректна даже когда полная максимальная группа больше. Поле complete — producer search completion в explicitly scoped domain, не независимо заверенный глобальный оптимум. Не трактовать verify_group_receipt(True) как проверку optimality.
- Chart с чужим case/context/version или изменённым candidate order отказывается; cap ranking не выдаёт частичный порядок как полный. Chart не может быть подложен в логическое чтение как доказательство.
- Графовые unknown/proposal нельзя promoted в авторитет. Формально независимые, но скрыто зависимые источники могут согласованно ошибаться; поэтому proposal-only сохраняется независимо от согласия.
- D02 verified count=0 — точный результат наблюдаемой совместимости в конечном declared domain, не доказательство отсутствия отношений во всём мире. Deferred count=None — совершенно другой результат. При ограничении explicit expansion независимо подтверждённое число сохраняется отдельно.
- На actual GY31 pinned source проверяется полный scoped typed graph, не Orange shortlist. Для сложной рекурсивной логики — Yellow, а не D01 fixed path. Ни один результат не даёт разрешения на исполнение или HKB write.

## Результаты
10 новых adversarial tests + 11 D01 + 4 D02 = **25/25 PASS**. D01 example и pinned smoke после исправлений совпали побитово с прежними outputs. D02 все 24 предыдущие receipts полностью совпали по status, reason, count, verified flags, logical-work cost и witness selection после исключения только wall_ns. Предыдущие example.log, pinned_adapter_demo.log, factored_count_receipts.json не перезаписывались. D03_GOA_PATCH.diff и D03_COUNT_PATCH.diff фиксируют минимальные изменения. Первоначальные hashes архивированы в D01_PRE_D03_SHA256SUMS и D02_PRE_D03_SHA256SUMS; новые checksum manifests охватывают текущие файлы.

## Передача в разработку
operator_manifest.json — машиночитаемые 11 операторов со статусами, входными и source prerequisites, раздельными budget contracts, C01/C04–C06/D02 evidence pointers и командами. Пока defaults для нативного организма остаются выключенными; реальная production lease/scope authentication, полная authority schema и причинная полезность спайкового чтения остаются вне этого эксперимента. Не реализована криптографическая проверка источников; не квалифицирована полнота глобального HKB, общая истинность или полная нативная генерация.

Воспроизведение (из operator_lab):
    OPENBLAS_NUM_THREADS=1 python example.py
    OPENBLAS_NUM_THREADS=1 python pinned_adapter_demo.py
    OPENBLAS_NUM_THREADS=1 python factored_count_demo.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_goa_api test_factored_count_adapter test_d03_audit
    sha256sum -c SHA256SUMS && sha256sum -c D02_SHA256SUMS && sha256sum -c D03_SHA256SUMS

Последний demo перезаписывает factored_count_receipts.json (wall time меняется); для проверки исходного сохранённого артефакта сначала проверять checksum, либо запускать run() в памяти и сравнивать без wall_ns. Не считать timing checksum deterministic.
