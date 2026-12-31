# M187. Натуральные описания → необозначенные физические области
Тот же официальный KIT subset (93 клипа, actual human captions). 6 subject-separated FIT/CAL/SUPPORT/HELD панелей, без action labels. Unsupervised temporal physical clustering (CAL paired MI against deranged clips); физическая квалификация получила 14 CAL/24 SUPPORT/16 HELD клипов, 28 квалифицированных held captions из 192. Lexical prototype learns from support motion+actual captions, one bundle per source motion, held query без physical gallery input.
| Mode | ungated correct/wrong | strict correct/wrong | ungated mispaired correct |
|---|---:|---:|---:|
| native64 |25/108|4/4|23|
| native position64|18/115|0/0|24|
| HDC512|24/109|0/2|24|
| BPE TF-IDF|23/110|1/2|19|
Ungated 105 ошибочных admissions на физически неквалифицированных captions у каждого arm; strict почти всегда отказал, а оставшиеся ошибки важны. Не предлагается production default. Диагностический недостаток M187: различным физическим клипам допустимо принадлежать одному домену; использование всех mismatched clips как отрицательных для **domain** допуска смешивает identity/provenance и membership. M188 разделяет эти цели, повышает требования к независимым источникам класса и проверяет nested BPE-HDC. Источник https://doi.org/10.1089/big.2016.0028.
