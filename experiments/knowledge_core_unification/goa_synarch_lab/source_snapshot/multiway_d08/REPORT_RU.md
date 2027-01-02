# D08 — точный multiway graph read: топология задачи важнее универсального оператора
Источники: [Ngo, Porat, Ré, Rudra, Worst-case Optimal Join Algorithms (2012)](https://arxiv.org/abs/1203.1952) и [Yannakakis, Algorithms for Acyclic Database Schemes (VLDB1981)](https://www.vldb.org/dblp/db/conf/vldb/Yannakakis81.html). Первое направление мотивирует совместное пересечение допустимых значений переменных вместо больших бинарных промежуточных результатов; второе — специальную обработку ациклических зависимостей. Здесь реализован компактный hash-intersection multiway prototype, **не доказательство formal WCOJ/AGM bound**, не импорт чужого кода. 
Immutable typed finite positive pair scope (3/4 variables, path/triangle/square), version digest, strict domain bounds, duplicate relation/row rejection, shape/context/version validation. Ни одного HKB authority, native или внешнего write. Точно вычисляет совместимые tuples в явно данном наблюдаемом наборе, не глобальную истину. 
16 FIT seed2027010273 (выбор лучшего фиксированного порядка по семейству только по FIT), 32 HELD seed2027010274 n8/12/16, 16 shifted seed2027010275 n20/24/28 unequal domains. Sparse, dense, skew, fanout. Все методы получают одинаковые actual finite pair relations. Независимый literal Cartesian oracle.
Отдельные цели **count-only** и **all tuples**; output list unordered exact set, не source-witness expansion. 
- Multiway: directional hash index + unary supports; при заданном prefix пересечение smallest allowed set с другими observed neighbor sets. Natural/reverse/degree observed support и FIT-best static order. 
- Strong binary: smallest relation start, bound-both filters first, connected least-average-fanout expansion; streaming indexed nested loops без материализации всех intermediate tables (не слабый naive Cartesian baseline).
- Binary+semijoin: exact two-pass path reduction; для циклов deterministic support fixed point, затем same binary.
- Factorized count: exact separator×free choices cardinality, direct separator relation when present, sparse square projection from complete branch if visible estimated work cheaper.
- Acyclic path count: exact sum-product tree DP, no tuple materialization.

Измеряются logical units на двунаправленное index construction, planning, intersections/membership, streaming prefix expansion, semijoin, actual output entries. No redundant sorting; deterministic integer set traversal. Scoped digest/validation outside logical ledger, wall time includes check. Равные caps32768/262144/10M; при cap no partial exact count or list. 1944 actual method-cap-purpose calls;1850 qualified exact parity,94 deferred. 5/5 tests. После дополнительной строгой проверки типов/дубликатов/shape весь logical result replay совпал точно (prevalidation_result.json, timing excluded). 

## Count only — специализированная арифметика сильнее enumeration
| HELD count | total work | cap32768 complete | cap262144 complete |
|---|---:|---:|---:|
| multiway FIT fixed | 377365 | 29/32 | 32/32 |
| streaming binary | 404711 | 29 | 32 |
| factorized count | **81513** | **32** | 32 |
| tree DP (paths only) | **9419** | **16/16** | 16 |

Shifted total work multiway degree574563, binary635602, factor count81908 (16/16 at cap32768 vs13/16 multiway); tree DP9485 over8 paths. Path-only FIT multiway140056 vs tree DP9419 main; shifted FIT167457 vs tree DP9485. 
Factorized count is cheaper *for count purpose*; not evidence cheaper full tuple read. In cyclic triangle/square, exact factorization counts without enumeration, in acyclic paths exact DP avoids recomputing common suffix subpaths. Do not compare these numbers with ALL-output and claim faster delivery of every tuple.

## Full tuple output — small conditional multiway advantage, not universal
| HELD FULL work | multiway natural | FIT multiway | strong binary | binary+semijoin |
|---|---:|---:|---:|---:|
| path3 |11711|11380|**11137**|12058|
| path4 |285156|281068|**276319**|278975|
| triangle |**33052**|33474|36339|44982|
| square |**368440**|368499|397972|412080|
| all32 |698359|**694421**|721767|748095|

Cyclic shapes natural multiway401492 vs binary434311 (−7.56%). Across all families FIT multiway −3.79%, but only9/32 paired wins (22 losses,1 tie); dense gains dominate sums. Degree multiway exact aggregate695038 vs binary721767, 11/32 wins. At cap262144 multiway32/32 complete vs binary31/32.
Shift full paths binary39503+309541; degree multiway40376+313286 (worse). Shift cyclic degree multiway36698+710131=746829 vs binary39148+773338=812486 (−8.08%). Overall shift degree1100491 vs binary1161530 (−5.25%, only5/16 wins). FIT-fixed order shifted1114067, worse than degree; no robust learned order benefit. At cap32768 shift multiway13/16, binary12/16. 
Observed wall timing alternating order by case+cap: despite logical work savings, median multiway slower than binary (HELD FIT paired +20.6µs initial run; shifted degree +69.8µs initial run), CPU implementation overhead. Final run raw wall stored separately; no hardware speed/energy claim. Semijoin mostly overhead: wins3/32 HELD and1/16 shift, including skew path4, sparse triangle; even exact two-pass acyclic reduction not automatically useful for tiny/high-output paths. Preserve negative.

## Assignment recommendation
- Exact count request: tree DP on explicitly acyclic path; factorized count on typed cyclic/finite separator shape. D02 actual GY31 already supplies independently verified count/blocks/witness contracts; this detached kernel is not a replacement.
- Full output request with cyclic constraints: optional multiway intersection reader merits further testing (index reuse, lower-level implementation, actual source receipts), especially dense/high intermediate fanout. Strong binary path first choice when explicit tuple output and narrow local scope.
- Do not infer proof/global closure from typed finite join; absent row is not negative evidence. Zero exact finite observed assignments differs from deferred count=None.
- No default promotion. Need actual current HKB source integration and independently qualified witness expansion; formal worst-case guarantee/production cost not established by this prototype.

Reproduce:
    python multiway_lab.py
    python -m unittest -v test_multiway_lab
    sha256sum -c SHA256SUMS

result.json timing-dependent; prevalidation_result.json preserved. No upstream or Kaggle changes.
