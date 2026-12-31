# M305 — многопереходная типизированная геометрия знаний OEWN

Новая исследовательская композиция `TypedRelationComposition` выполняет 1–3 последовательных unbind/retrieve в текущих HDC microzone; каждый переход конкурирует со всем атласом, затем source qualification проверяет декодированное множество, не заполняя отсутствующие цели. Полный observed inventory и неопределённые/не наблюдавшиеся источники различаются. Результат — inferred path со свидетельствами наблюдённых рёбер, не новое наблюдение и не выполнение действия.

Actual Open English WordNet 2025, 107 519 конкурирующих synset ID, 86 184 наблюдаемых subject (80%, immutable hash split). Остальные ID допустимы как цели, но не как источник продолжения. Три независимых atlas seed, 24 заранее выбранных 2–3-hop запросов на панель с complete/unresolved стратификацией, oracle — граф только для независимой проверки. Ни лексический текст, ни готовая прямолинейная цепочка не подставляются в reader.

- 71/71 настоящих путей получены; 72/72 exact path set + status, включая 36/36 unresolved, 0 ложных complete. 127 source witnesses. 71/72 запросов хватило 256D, одному 1024D; split fallback не понадобился. Это умеренная выборка преимущественно небольших degree, не глобальная оценка высокой нагрузки.
- В каждой панели отозван реальный промежуточный edge, те же 24 фиксированных запроса. 72/72 stale receipts отвергнуты, 72/72 обновлённых query точно соответствуют oracle, 65/65 независимых path/witness сохранились точно; 7 зависимых. Неизменные ID и atlas.
- Время 0.87–1.03 s на 24 query в detached CPU (после загрузки source, включая проверку); не whole-organism runtime. Unit: foreign/stale, forged permission, observed empty, unknown continuation, frontier bound, partial revoke and exact unrelated witnesses.

Это практическое многошаговое вычисление из распределённой памяти с изменяемым M, но пока запрос начинается с квалифицированного synset ID, не натуральной речи 64D. Следующий шаг — degree-stress и соединение с current lexical cue authority, сохраняя различие фактов и выводов. [Open English WordNet](https://en-word.net/downloads), CC BY 4.0.
