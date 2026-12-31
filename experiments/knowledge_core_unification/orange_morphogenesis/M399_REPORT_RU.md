# M399 — строгая статистическая квалификация открытия скрытой топологии

M398 false qualification 2/24 на искусственно shuffled controls. Вместо уменьшения threshold под HELD, применён max statistic: для каждого участника независимо переставляем целые шестиканальные наблюдения между шестью opaque action IDs. В каждом переставленном наборе снова ищем максимум **по всем 60** графам. Monte Carlo p=(1+число maxima>=observed)/(255+1), numerical tie counted conservatively. FIT и отдельный CAL: обе p<=.05, одновременно тот же уникальный topology winner. Источники: [Hemerik & Goeman, Exact testing with random permutations](https://arxiv.org/abs/1411.7565), [Phipson & Smyth, Permutation p-values should never be zero](https://arxiv.org/abs/1603.05766). Это проверка global group-exchangeability null, не вероятность правильности конкретного графа; при отсутствии обменности/поддельных групп гарантия не применима. Выбор лучшего графа включён в каждый null draw. 255 draws, зафиксированный seed/alpha; p=1/256 значит resolution, не более высокая точность.

Оптимизация: P²=P, ||PX||²=tr(P X Xᵀ), поэтому пакетный covariance contraction считает max scores без materialization 60×all projected raw rows; сравнение с независимым полноразмерным M398 score в tests (atol1e-14). Пин включает source-bound discovery, seed, число повторов, alpha, observed null maxima digest. Отзыв FIT/CAL блокирует одну собственную inferred receipt. Никакой observed fact authority и права исполнения.

| HAPT panel cohorts | До qualification | После M399 | Аннотированный oracle exact среди допущенных | HELD vote совпал |
|---|---:|---:|---:|---:|
| M398 прежние 24 |23|23|23/23|16/23|
| 24 новые seed M399 |23|23|23/23|20/23|
| Всего реальные |46/48|46/48|46/46|36/46|
| Independently shuffled |2/48|0/48|n/a|n/a|

Все 48 реальных panel FIT и CAL p=1/256; 46/46 квалифицированных графов совпали с аннотированной структурой, 46/46 receipts блокировались при отзыве. 46 правильных топологий не равно 46 независимым организмам: это повторные split реального корпуса (13/9/7 участников), люди повторяются между split, группы разделены внутри каждой панели. Один shuffled control имеет обе p<=.05, но CAL disagreement его не допустил. HELD consistency только 36/46: неопределённость сохраняется. 0/48 empirical false qualification не универсальная гарантия. 2/2 tests, exact batched score, reproducible nonzero p and revocation. Никаких endpoint labels в алгоритме открытия, но трехсостоянийный полный directed hypothesis class задан заранее; не доказательство языка и нативных spike semantics.
