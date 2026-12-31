# M299 — физиологическая реактивация порядка после паузы

Три свежих изолированных native Flat299101/111/121, по 4 held независимых actor, 17 520 физических тиков +192 warm, 12/12 точное replay. M295 extended: идентичное конечное C, 32 ticks без rich field, один фиксированный 4-tick native 64D pulse равной исходной норме vs continuation, затем те же 12 ticks. Реальные измеренные инновации для offline teacher, переставленный порядок — counterfactual, не факт; одинаковый pulse во всех arms и отсутствие rich field во время read.

| Участок | Continuation own/opposite/wrong branch MSE | Pulse own/opposite/wrong |
|---|---|---|
| Delay | .234598/.241987/.212382 | exact same |
| Probe | .001969/.002212/.002019 | .001930/.002133/.001937 |
| Tail | .000595/.000726/.000679 | .000559/.000662/.000617 |
| Both | .000938/.001098/.001014 | .000902/.001030/.000947 |

После 32tick delay физиологическая разница почти затухла. Pulse не улучшает строгую двустороннюю order qualification: на probe 1/12 в обеих группах, на tail 2/12 continuation против 1/12 pulse, both2/12 в обеих. Probe spike teacher distinct3/12, actual3/12, совпадение только1, 2 false in teacher-null. Delay actual5 distinct, но 4 false. Не установлена латентная память порядка; небольшое абсолютное изменение branch MSE недостаточно. M301 проверяет локальную slow physiological trace, не принудительное восстановление/decoder. Источники: [Wolff et al.](https://doi.org/10.1038/nn.4546); [Mongillo et al.](https://doi.org/10.1126/science.1150769); [контроль альтернативного объяснения](https://doi.org/10.1371/journal.pbio.3001436); [KIT](https://doi.org/10.1089/big.2016.0028).
