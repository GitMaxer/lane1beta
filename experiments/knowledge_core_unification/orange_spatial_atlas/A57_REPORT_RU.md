# A57 — фазовая суперпозиция vs внешнее произведение при равном бюджете C

Мотивация: Vishwakarma & Agostino, [Phase-Associative Memory v3](https://arxiv.org/abs/2604.05030v3) (2026), комплексное внешнее произведение и сопряжённое чтение. В статье real SAM имел более низкий абсолютный loss на всех измеренных размерах, несмотря на более крутой PAM scaling slope. Здесь **не** воспроизводится языковая модель PAM; проверяется геометрический conditional retrieval.

Три новых seed11601–3, real EWT dev CAL vs GUM/PUD HELD за вычетом train/dev точных tuples. Настоящие BPE canonical source (8×5 uint8 и вложенные гармоники из того же источника, не восстановление из C64), synthetic banks 64 CAL/96 HELD на seed/load. Все 50 257 кандидатов, две известные роли S/V задают ключ; значение O не передано reader. C phase: поэлементное произведение+сумма, complex outer: S=sum(k v^T), read conj(k)^T S; real outer: та же real representation. Длина ключа 2/4/8 complex (соответственно 4/8/16 real) выбирается строго CAL по clean и .3; real/complex value widths определяются фиксированным общим числом real scalars. FP64 accumulation при сопоставимом **FP32-equivalent** payload 64/256/512D, float32 scoring; не actual FP32 bank wire benchmark. Числовые chart bytes, candidate cache и actual read dims в JSON.

|width/load|phase clean / noise .6|complex clean / noise .6|real clean / noise .6|
|---|---:|---:|---:|
|64/2|288/267|270/220|227/170|
|64/4|132/63|124/57|79/43|
|64/8|21/10|26/5|14/4|
|256/4|288/288|285/281|276/267|
|256/8|269/218|248/194|223/187|
|256/16|129/66|114/69|116/65|
|512/8|288/286|285/282|280/272|
|512/16|272/221|243/192|228/173|

Каждая пара /288 held. При равном persistent бюджете уменьшение projected value space у матричной геометрии часто съедает выигрыш от cross-key contraction; нет robust superiority над полной FHRR phase geometry. Не продвигать матрицу в default C. Это negative control для гипотезы о «математически более сильном» представлении, не оценка полноценной PAM/SAM или нового обученного readout. Адаптивное расширение, source-key partition, верификация и evidence-qualified refusal остаются предпочтительнее. 
