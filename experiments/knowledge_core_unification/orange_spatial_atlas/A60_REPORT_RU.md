# A60 — обязательный минимум полос против CAL-оптимизации ёмкости

Повтор точных panel A58 seeds11701–3 и held observed banks. Pure local4 C, 256/512D фиксированные real coords; фактический FP32 bank, все 50 257 BPE candidates. Greedy original count/(bands+1) может оставить малый occupied chart без данных. Floor сначала даёт 1 band каждой occupied partition, если бюджет позволяет, остаток greedy. Utility dynamic finite composition выбирает allocation по ожидаемой per-query fidelity из monotone CAL capacity curve (actual EWT dev banks, clean/.3) с той же floor. Никаких held object values для выбора allocation. В 256D после заполнения четырёх ячеек остатка нет.

|width/load|greedy clean/.6|floor clean/.6|utility clean/.6|greedy unfunded /288|
|---|---:|---:|---:|---:|
|256/4|288/288|288/288|288/288|0|
|256/8|241/213|271/234|271/235|42|
|256/16|166/86|145/70|145/70|29|
|256/32|32/15|30/12|30/12|25|
|512/4|288/288|288/288|288/288|0|
|512/8|288/288|288/288|288/288|0|
|512/16|274/224|278/222|278/225|4|
|512/32|121/77|121/77|108/81|2|

Обязательный минимум устраняет **102/102 unfunded** при достаточном общем бюджете; at 512D/load16 +4 clean, в прочих случаях зависит от нагрузки, особенно 256D/load16 теряет 21 correct. CAL utility не показывает стабильной победы над простым floor, имеет reader-dependent calibration, потому не утверждаем универсальный адаптивный закон. Floor — полезная проверяемая policy для lifecycle и гарантированной ненулевой ширины занятой ячейки, **не** гарантия правильного объекта. При невозможной ёмкости расширять только по явной source/layout квалификации или отказывать. Одинаковый persistent budget, chart/calibration metadata отдельно; no native. Unit tests floor и monotone curve.
