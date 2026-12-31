# M413–M415: границы морфогенеза HMT на реальных адресах

База: `0f57302` (HMT‑2); Orange до цикла `d55fb11`. Исследовательские компоненты, никаких изменений `ziwago`, native defaults, CI gate, shared или main.

## M413 — независимая корпусная проверка

UD English-EWT [r2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.18), отдельные train/dev/test файлы с SHA-256 в JSON; реальные GPT‑2 BPE source addresses. Лемма, ID и точный адрес не перекрываются между FIT/CAL/PROTECTED/HELD; в каждом из шести повторных разбиений одного корпуса 6 736 фактических captured токенов. Негативы внутри грамматической роли, а обучение HMT‑2 использует лишь точный sparse-overlap как цель. Открытая chemistry — модельная квитанция, не живой Flat.

* 40 416 captured: 47/48 модулей не нашли сохраняющую FIT замену, 1 отвергнута CAL, 0 активировано. Поэтому случайные замены с равным **нулевым** бюджетом совпадают с baseline и не являются доказательством преимуществ.
* 1 438 HELD морфологических сравнений: HMT‑1/HMT‑2 1 172 L2, 1 210 cosine; точное sparse 1 272 строгих wins и 92 ties. 3 072 HELD generic token triplets, exact-sparse nearest vs farthest: HMT L2 1 938, cosine 2 008 из 3 072. Это демонстрирует потерю различимости при проекции, не доказательство семантики.

## M414 — совместимость без подмены qualification

Отдельный no-Git источник: 235-файловый HMT‑2 runtime `c1e83049…` → точный ранее рассмотренный 233-файловый `87de8c34…`; оба HMT модуля вынесены рядом, байты неизменны, старый `sdr.py` восстановлен только в копии. Внешний явный вызов, без инъекции метода. 27/27 адаптированных HMT1/2 тестов; 12 288/12 288 реальных GPT2 source rows, 491 520 адресных значений и 786 432 адаптивных координат совпали битово; 192/192 модельных состояний по восстановленному source ledger и 3/3 настоящих снимка paused physiology совпали. Нет нативных spike ticks в этом сравнении. Это альтернатива размещения, **не** новый пройденный consumer/native Wave42 gate и не предложение обходить его. Shared HMT‑2 имеет три отдельных exact-runtime блокера Purple/Blue.

## M415 — сохраняющая выпуклая метрика без изменения геометрии

Мотивация: [Understanding Hyperdimensional Computing for Parallel Single-Pass Learning, NeurIPS 2022](https://proceedings.nips.cc/paper_files/paper/2022/hash/080be5eb7e887319ff30c792c2cbc28c-Abstract-Conference.html): VSA expressivity and Fourier similarity. Вместо смены частоты — 32 парных положительных коэффициента, `sum(w)=32`, `0.25<=w<=1.75`; вращение внутри каждой Fourier-плоскости сохраняет взвешенную L2. FIT-only LP максимизирует ограниченный signed margin по истинному sparse gap, защищает каждую старую правильную FIT-строку (>= половины прежнего margin); CAL и PROTECTED могут только отвергнуть, при veto возвращается точная unit metric. Два теста LP/rotation. Не меняет 64D координаты, физиологию или readout; detached SciPy-компаратор.

Шесть новых seed-разбиений: необъявленная к применению raw candidate повышает HELD source rank 1163→1216/1352 (64 gain, 11 loss), морфологические L2 1204→1254/1438 (65 gain, 15 loss). На независимых generic vocabulary triplets 1979→1967/3072 (131 gain, 143 loss). Все 6 квалификаций корректно отвергнуты CAL, поэтому допустимая метрика сохраняет baseline в точности. Локальная адаптация без глобального retention не подходит как default. Следующий шаг — изолированный source/support-gated dual metric и оценка риска переворотов (не удалять защиту ради выигрыша).
