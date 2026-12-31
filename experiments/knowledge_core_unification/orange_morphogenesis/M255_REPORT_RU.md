# M255 — пакетная requalification множества HKB-derived chart

В M252 каждое обновление owner требовало построить реальную модель заново, хотя отозванная source dependency может быть совершенно чужой. M255 использует `refresh_fields`: одна независимая canonical HKB view на одно поколение существующего ExperienceCore; проверяет exact active receipt и scope/context/predicate для всех зависимостей каждого process-owned model, дедуплицирует проверки. Только если все прежние active receipts совпадают, выдаёт новый generation-bound read с той же immutable W и model pin. Invalid charts возвращаются как None, старое поколение остаётся stale. Нет нового владельца фактов, coordinator/lock или доверия к произвольной внешней W.

Три реальные KIT source panels, по 13 перекрывающихся локальных моделей (25 FIT/8 CAL или full50). Unrelated actual source publication:

| Panel | Individual cold rebuild | batch refresh | speedup |
|---|---:|---:|---:|
|255101|1.569 s|.089 s|17.63×|
|255111|1.899 s|.099 s|19.17×|
|255121|1.999 s|.099 s|20.16×|

**47658/47658** exact held coordinate comparisons. This is measured detached CPU requalification of 13 charts after one publication, not whole organism acceleration, device energy, or RSS. Source withdrawal tested in two *independent* branches from same owner state, not sequential survivorship:

- FIT source retired: 27 dependent models refused, 12 survivors 7332/7332 coordinates exactly preserved; 27 independent cold rebuilds exact, 16496 derived coordinates changed, 23 models change rank.
- CAL-only source retired: 24 dependent models refused, 15 survivors 9165/9165 coordinates bit-exact; 24 exact cold rebuilds; only 1222 changed output coords, one rank changed. Even when predicted weights unchanged, old CAL provenance is stale and must be requalified/rebuilt.

One additional focused unit, including foreign owner, duplicate model, closed model, stale old lease and unaffected immutable W sharing. Single-writer detached harness, process-owned objects, no hostile-code/concurrency guarantee. Good review candidate for owner-level read cache when many source-derived microzones coexist, not yet native hot path. [KIT](https://doi.org/10.1089/big.2016.0028).
