# Orange M387–M388 · cold-identity и накопительная история исправлений M

База — Wave18 `3ea81a6eae9116a4c6d0f4acabb262ebe5a83a19`, Orange merge `9c3b821e4d26d7528f7648b5d5e822d2ca8659b9`. Все общие файлы на момент синхронизации были идентичны общей ветке, 1027 собственных исторических пути сохранены. Девять усиленных Wave18 исходников приняты, а не переопределены старыми версиями.

## Узкий инженерный пробел

Wave18 правильно запрещает одинаковые FIT/support/reference token bytes под разными именами при fresh FIT. Холодный M381 v1 не содержит name-independent content pins, поэтому v1 не доказывает эту независимость после восстановления. Кроме того, имя отозванного FIT-пакета запрещено при исправлении chart, но переименованные байты могут вернуться сразу либо через несколько последующих ремонтов. Это не дефект нативного readout: недостающий контракт идентичности и жизненного цикла исследовательской M.

**M387** — opt-in архивный v2 envelope. Существующий v1, коэффициенты и owner pin остаются побитово теми же. Внешний канонический envelope связывает точное содержимое FIT inventory, inner v1 SHA256 и текущий owner. Restore требует независимые trusted source pins и content pins. Старый v1 может быть повышен только при наличии всех подлинных FIT-пакетов, проверенных относительно ожидаемой истории. Данные не выдумываются; старые квитанции и исходные архивы сохранены.

**M388** — локальный repair guard и отдельная accumulating lineage receipt. Любая добавляемая FIT-идентичность не может использовать содержание ранее отозванного источника. Строгий путь отслеживает две вещи: точное поколение chart и накопленные tombstones содержимого/имени. Каждое последующее состояние связано с предыдущим pin; перед staging проверяется ровно один actual withdrawn FIT source и неизменность всех других owner/bank pins. История экспортируется и восстанавливается отдельно, с trusted expected pin. Результат — приватный prepared collection, не автоматическая публикация в ExperienceCore.

Формально при истории $T^c_g$ и отзываемом источнике $s$:

`T^c_{g+1} = T^c_g ∪ {H_content(s)}`.

Для любого нового FIT $x$ требуется `H_content(x) ∉ T^c_{g+1}` и аналогичное условие для source identity. Хеш контента включает точные token-row length и little-endian bytes независимо от имени/формата Packet vs PackedPacket. Это **не** дедупликация перефразировок и не аутентификация независимых людей.

## Проверки

- Три независимые синтетические инженерные панели, 512×128, 36 FIT источников на chart; 1536/1536 текущих qualified полей и квитанций exact после cold restore, 1536/1536 соседних полей/квитанций exact после двух ремонтов. В v1 засвидетельствован name-only пропуск; v2 отказал 3/3 переименованным FIT/support aliases, lineage отказал 3/3 более старым переименованным отозванным источникам. История восстановлена между двумя ремонтами.
- На этой панели v1 11 448 B, v2 14 448 B (+3000 B за 36 content pins и envelope); отдельная lineage receipt после первого ремонта 621 B. Время restore ~0.89–1.07 ms на данном стенде, не throughput организма. Точная независимая проверка source maps, старого generation pin, недостающих/дублированных/переименованных migration packets и переписанного outer header.
- 15/15 targeted tests, включая guards Wave18, legacy exact archive, cold v1 fixture, cumulative repair. Новый isolated runtime closure: 39 source modules, 40 test modules, 51/51, без импорта torch/ziwago/sklearn/benchmark. [Panel JSON](M387_M388_PROJECTION_CONTENT_LINEAGE_RESULTS.json), [closure JSON](M388_CONTENT_COLD_CLOSURE_RESULTS.json).

## Границы и следующий шаг

Это синтетический engineering regression и проверка существующего cold fixture, не новый реальный WikiText/HAPT/native запуск. Нативный runtime/CI/source-gate/main/shared branch не менялись. В новой cloud-среде прежние сырые данные и torch отсутствуют; нельзя объявлять физический прогон без их восстановления. Архив v2 не добавляет CAL singular values и не делает старый FIT пригодным для нового обучения. Lineage требует сохранения отдельного trusted history pin на стороне существующего авторитетного owner; нельзя считать потерянную историю новой чистой. Не заявляется atomic cross-owner disk commit, power-loss proof или universal machine unlearning.

Следующий смысловой этап: воспроизводимые наблюдаемые направленные роли и перенос на новые формулировки; равнодозовые wrong-direction/endpoint/zero controls при fixed cue и весах. Из Wave18 сохранить lexical lease/concordance и hard-class контроль, не дублировать уже внесённую synthetic parity. Новую проверку physique делать только в независимой квалифицированной среде.
