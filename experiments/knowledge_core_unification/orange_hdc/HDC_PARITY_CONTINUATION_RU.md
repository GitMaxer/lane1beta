# После 10-часового цикла: геометрия чётности, точная защита и источник-обусловленная пластичность

## Что нового (HDC222–226)

1. [HDC222](HDC222_REPORT.md): чётные ядра отождествляют антиподы, нечётные сохраняют знак. Теоретический Gaussian signed-square kernel подтверждён на двух новых native basis, отдельная mixed parity кодировка сохраняет оба свойства без увеличения 256D. В контролируемой задаче чётные/нечётные отдельно строго проваливают противоположную задачу; mixed 24,958/24,960 и24,960/24,960. Это простой синтетический эксперимент.
2. [HDC224](HDC224_REPORT.md): при высокой плотности и шуме выигрыш не абсолютен. В зафиксированном clustered grid 64 odd/192 even сбалансировано лучше 128/128, сильные коллизии опускают результаты. Не выбираем production width по held.
3. [HDC225](HDC225_REPORT.md): на одном общем W и полной конкуренции 3N synthetic output vocabulary, выделение even/odd по предъявленному типу операции даёт bit-exact удержание A scores под B-learning. Цена — B accuracy ниже typed MAP.
4. [HDC226](HDC226_REPORT.md): сочетание shared odd и source-private even residual возвращает часть потерянной пластичности. Native-basis synthetic64/192: 6,162/9,216 правильных A сохранены точно, B39.01→55.45%, обычный MAP53.23% с частичным забыванием A. Half split128/128: private additional storage −49.81% относительно полного private correction, B scores exact. Не бесплатное увеличение capacity: измеримый дополнительный payload, source contract и другие oriented операции остаются открыты.
5. [HDC223](HDC223_PREREG.md): настоящий новый четырёхрежимный causal contrast raw square/absolute linear/signed linear/signed square на fresh seed22217. Компонент signed-square проверен на реальном source/BPE/physical fixture, все 8 тестовых записей pass. Full owner run separate and pending, no behavior claim until exact terminal independent verification.

## Архитектурная гипотеза

Для симметрии Z2 (u→−u), представление F(u)=[O(u),E(u)] с O(−u)=−O(u), E(−u)=E(u). Диагональный оператор T=diag(−I,I), матрицы P_odd/P_even образуют ортогональные подпространства. Чётная проекция сохраняет класс эквивалентности, нечётная — направление. Но нельзя считать любой биологический или семантический переход преобразованием u→−u: связь должна быть установлена причинно с actual input/operator source.

Linear projection from 64D input has at most rank64 regardless of width256; odd linear width beyond rank provides finite-projection conditioning, not independent linear degrees of freedom. Even nonlinear block potentially spans many more quadratic degrees, and signed-square uses different odd nonlinear geometry. This motivates asymmetry of the width budget, but exact optimum depends on actual source/tasks.

A invariant read f_A=P_even f. For B update ΔW_B, define W_shared=W_A+P_odd ΔW_B. B scoped private payload supplies the absolute trained W_B=P_even(W_A+ΔW_B) even rows for changed columns. Thus A scores at fixed f_A and verified route satisfy f_AᵀW_shared=f_AᵀW_A exactly; B materializes the originally trained W_B exactly. Preserve the existing source/fact revision and independent eligibility gates (HDC196/199/214), atomic bank rollback and complete token inventory. The private overlay is a numerical storage/readout contract, never source authority.

## Приоритет реального нативного интеграционного теста

- Complete HDC223 first, compare four modes with same original root and natural EOS/held A/B, negative inputs. No interpretation if initial root/receipts fail.
- Implement separately scoped parity route of actual decoder features only on independently declared operation with a proven orientation symmetry, use same-vocab teacher and output. Do not equate current partner query with invariant operator simply for a positive result.
- Add source-private even overlay following exact existing native source lifecycle; keep shared odd updates limited to compatible scopes; verify current query/bank/fact permit before and after each actual score and teacher. No retrospective knowledge authority from geometry.
- Actual paired A-before/B-after, held unseen formulation, unknown/conflict, full physical trajectory root and same-source scope. Separate code drift and W drift; frozen A scores alone are insufficient if old physical features change. Require new independent sources, epochs/owner and both held criteria. Full scale and energy separate.
