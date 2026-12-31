# M188. Отличаем membership от source identity; вложенные лексические HDC
На том же 93-клипном KIT pilot: physical CAL class-specific radius/margin (не <3 CAL subject groups), two-view agreement; source identity установлена из CRC+SHA, а не требованием отличить любые два клипа одного домена. Support домены не менее 2 отдельных subject groups. Никаких held captions при построении. Физически квалифицировано 74 CAL, 70 SUPPORT, 50 HELD (89 held captions, против 28 M187).
| mode | HELD ungated correct | mispaired correct | strict correct/wrong |
|---|---:|---:|---:|
| native64 |71|57|10/7|
| native position64|67|58|4/14|
| position-HDC512 |64|59|6/11|
| BPE TF-IDF |69|56|9/6|
| nested BPE-HDC128 |71|55|12/7|
| nested BPE-HDC256 |70|50|9/6|
| nested BPE-HDC512 |67|60|8/7|
192 captions; ungated принимает все 103 physically unqualified (не доказательство неправильного смыслового класса, но нет физического права на него). Strict ошибки преимущественно из physically unqualified. CAL-only выбор: 5/6 панелей имеют возможное разрешение; 16 good/11 wrong, 136 отказов, шестая полностью отказывает. Вложенное D=128 на этой малой выборке не хуже 256/512; нет основания выбирать D глобально. Реальные описания лучше связываются с физическими доменами, но **без независимого физического подтверждения не квалифицированы**. Нужен более широкий subject-group dataset. Источник https://doi.org/10.1089/big.2016.0028.
