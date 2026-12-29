# V633 — A-only contextual role crossover при фиксированном обученном W

**Статус:** opt-in research runner; native experiment запущен, результат ещё не подтверждён.

V632 BPE/VSA аудит дал guarded dev localization 18/18 вместо 6/18, correct unrelated decline 24/24 вместо 6/24; fresh input recall 18/30 без выигрыша по сумме. Проверяем, переносится ли это на native free generations, а не только на идентификацию входного слота.

Seed 6295, исходный B inventory и V631 slab learning без изменения коэффициентов или curriculum. Bheld включает прежние 18 dev queries и 18 новых output-reserve форм, не бывших в V632 input audit, не используемых в source replay. После B4 и mixed выполнить original map evaluation → guarded expanded map evaluation → original repeat. Между ними проверены exact owner digest, named weight pins, projector SHA, hippocampal memory pin, raw original-repeat parity. Input-only context model fit исключительно из A contrast inputs 113–118 и A-only negative inputs; B fillers/labels/heldout в fit не участвуют. No output lookup/routing, no forced EOS. При guard decline используется штатный fallback, не объявлять это learned refusal. Prior V631 slab W hashes and original raw rows checked on shared dev inventory; if divergence, report within-owner result separately.

Fresh forms fixed before running: "Please give the chemical symbol for atomic number {n}.", "Element numbered {n} is denoted by which symbol?", "Which abbreviation is assigned to atomic number {n}?" (last has no learned lexical marker). Не использовать результаты резервных форм для выбора направления или обучения. Native result and limitations to be appended after verification.
