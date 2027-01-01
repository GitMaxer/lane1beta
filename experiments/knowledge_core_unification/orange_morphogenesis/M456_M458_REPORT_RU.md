# M456–M458 — нативно приобрести роли отдельно, затем проверить новый joint

На точном stock HMT-7 runtime (245 Python, SHA 682fec6b…c44) два новых Flat 2×128. Из фиксированных Blue source TRAIN observations выбираются по два разных контекста для каждой из шести категорий двух ролей: 12 однотокенных уроков, три волны, два повтора на волну, 720 физических training ticks. Все 50 257 токенов зарегистрированы до обучения; ответы не входят в prompt. Ни один joint prompt, двухтокенный ответ или длина joint не обучаются. 9 пар × AB/BA переставляют те же две видимые клаузы. Независимая штатная free generation с natural EOS, raw argmax and actual frame ledger. No target injection.

| fresh owner / mode | isolated learned complete | joint eligible (both exact single skills) | joint native complete |
|---|---:|---:|---:|
|456101 stock|0/12|0/18|0/18|
|456101 phase_split|8/12|8/18|0/18 (0/8 qualified)|
|456101 shared_half|0/12|0/18|0/18|
|456111 phase_split|5/12|4/18|0/18 (0/4 qualified)|

Phase split — **уже существующий Blue механизм**, не новая архитектура Orange: complementary typed feature-coordinate masks по фактическому native language_onset, тот же mask используется при чтении и credit, same-budget shared_half control, без маски словаря. 456101 stock replay: первоначальный прогон физически завершил обе оценки, но отчётный typo NameError в конце; сохранён первый failure artifact. Повтор исправленным кодом дал побитово одинаковые 12/12 native rows, 18/18 joint rows и все выбранные CA3 pole signatures; fingerprint всего owner между процессами отличается, но каждый собственный rollback exact. Не выдаём output parity за cross-process full-state identity.

Stock и shared_half 456101 выдают immediate EOS во всех single/joint. Phase split восстанавливает часть однотокенных навыков; в первом owner все 18 joint возвращают один и тот же "silver" с natural EOS, в том числе 8 пар с приобретёнными constituent single skills. В каждом проверенном AB/BA фактические два CA3 полюса совпадают с изолированными и возвращаются в правильном порядке. Следовательно, в этом контролируемом случае CA3 **уже** сохраняет порядок двух знакомых клауз; проблема после него — объединение/передача в генеративный контур, а не только retrieval. Действующий _decoder_query симметрично нормирует сумму полюсов, хотя физическая подготовка и motor path зависят от порядка. Это гипотеза локализации, а не исключительное доказательство одного механизма.

Следующая проверка M459: обе независимо приобретённые role prompts сохраняются как source-authorized queue, следующий реальный локальный сегмент начинается только после фактического nonempty EOS предыдущего; сравнить непрерывное состояние с reset control при общем бюджете реальных решений и активным wrong-role. Это диагностика последовательного нативного readback (два сегмента), **не** доказательство свободного joint выражения одной реплики; для последнего ещё нужна причинная обратная связь без внешней сборки ответа.
