# Wave18I — повтор 11239 с корректным source-only разбиением и полным кодбуком

1512 фактических нативных тактов. Held transversal (0,0), (1,2), (2,1) выбран только по acquired posterior, label coverage после выбора: copper/marble/velvet по два в TRAIN и два в novel. Вновь шесть подтверждённых bank rows, 12 согласованных запросов и шесть конфликтов, native owner/W фиксированы на всех свободных тестах.

| Arm | Native exact+EOS | TRAIN | Перефразировка | Новая пара | EOS |
|---|---:|---:|---:|---:|---:|
| Original | 9/18 | 4/6 | 4/6 | 1/6 | 18/18 |
| Source-compatible | 12/18 | 4/6 | 4/6 | 4/6 | 18/18 |
| Deranged posterior 1 | 8/18 | 4/6 | 4/6 | 0/6 | 18/18 |
| Deranged posterior 2 | 10/18 | 4/6 | 4/6 | 2/6 | 18/18 |
| Native cosine nearest without posterior | 12/18 | 4/6 | 4/6 | 4/6 | 18/18 |

Все arms сохраняют 12/12 точных согласованных native receipts. Правильная типизированная M-совместимость лучше обоих переставленных источников, но **не лучше сильного nearest** на независимом owner; на 11213 только +1 ответ над nearest. Совокупно два codebook-covered прогона 30/36 qualified,29/36 nearest,21/36 stock: слабое преимущество, без основания заявлять устойчивый causal source advantage. Все 6 novel используются как сочетания ранее предъявленных классов, но не как новые downstream row. Декодер copper не освоил в полном выражении даже два TRAIN примера, несмотря на теперь корректный протокол. Следующее: физически проверить removal common ONSET mode с независимой fresh CAL и равнобюджетными rank/norm контролями, не подгонять HELD; затем динамическая source lexical typing на новом материале.

Seed11273 и 11279 заранее выделены для свежей calibration; native experiment helper расширяет только seed whitelist, существующие параметры и native файлы не изменены.
