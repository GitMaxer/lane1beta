# P390 — полный независимый prospective32 cohort: 1/6 arm, 1/3 seed строго квалифицирован
Все шесть заранее зарегистрированных source-paired native CPU arms выполнены полностью, без A/B feedback или mid-course selection. Official BPE, 32 fixed fit-only waves; 16-wave panels только диагностические. Каждая source arm 512 actual training ticks, всего 3 072 training +1 621 read-only evaluation = **4 693 measured native physical ticks**. Primary gate old6 + monitorA6 natural free EOS на wave32. B не используется для допуска; в таблице полный результат old/A/B.
 
| Seed | Exact source | Wave16 correct | Wave32 correct | Wave32 exact content | Strict gate | Ticks |
|---|---|---:|---:|---:|---|---:|
|12623|start-common HMT12|1/2/1|0/0/0|6/4/2|false|780|
|12623|detached HMT12+P262|6/4/2|6/6/3|6/6/3|TRUE|791|
|12629|start-common HMT12|0/0/0|0/0/0|0/0/0|false|764|
|12629|detached HMT12+P262|5/4/3|0/0/0|0/0/0|false|779|
|12637|start-common HMT12|1/1/3|3/4/1|6/5/4|false|788|
|12637|detached HMT12+P262|0/0/0|6/5/5|6/5/5|false|791|
 
Current-cycle stock source 0/3 qualified, detached fallback 1/3 on paired fresh seeds. 12637 fallback **not qualified** despite 16/18 exact free content+EOS (old6/A5/B5); no lowering A requirement, no HKB transfer attempted. Only 12623 fresh fallback has exact current-source old6+A6 qualification and separately sealed actual direct HKB transfer. 12623 first two launched source arms predate private unqualified retention amendment; only strictly qualified fallback state preserved. Remaining unqualified states 12629,12637 both source arms retained privately strictly diagnostic, exact receipt/source/state bindings, no public snapshot bytes or identifiers.
 
### Локализация, source effect and stability
Initial raw pin equal within all three source pairs. Same 512 training ticks each, first divergence native training receipt wave6,11,7 respectively; 21/32,19/32,19/32 receipts differ. Source fallback isn't a monotonic event gain (12637 stock188 updates/68 eventless vs fallback179/77). Distinct nonlinear learning/physiology trajectories. 12629 fallback temporary wave16 gain12/18 free correct completely collapses at32, all18 onset no_mesh_event; stock likewise. Fixed prereg avoids cherry-picking apparent intermediate success. 
   
Final first-loss across 108 actual wave32 rows (all source arms): 39 correct content+natural EOS; 41 native onset silence; 19 exact content then missing continuation event; 8 premature learned EOS, 1 wrong or partial content. In particular 12623 stock and 12637 stock have large completion loss despite available semantics; 12629 failure is earlier onset. 12637 fallback remaining two errors are eventful premature EOS and wrong/partial content, not solved by blanket silent-retry window. Do not equate physical event repair with semantic acquisition or assume more training always helps. Candidate source fallback useful but not universal; no runtime activation. 
   
Previously sealed P390 5 748 distinct physical ticks +4 693 cohort +141 exact requalification +829 independent fresh native HKB = **11 411** actual cumulative distinct CPU Flat ticks at this checkpoint, excluding any ongoing composed native trial, detached receipt checks or zero-tick calibration. Source-paired training/cost and loss evidence in evidence/prospective32-final.json, complete old/A/B receipts all six arms.
