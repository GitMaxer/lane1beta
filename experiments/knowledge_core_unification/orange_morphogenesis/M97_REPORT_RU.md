# M97 — подготовленные shards без pruning: точность есть, ускорения нет

M94/M96 не нашли безопасного сокращения физических ветвей. Вместо
удаления веса подготовили богатые входные shards заранее, затем
вычисляем native branch step из отдельных (unchanged 64D cue, shard).
Геометрия, порядок FP multiply, K×D слоты и физический алгоритм
не меняются. Запрещены energy-matched изменяемая topology и
изменение rich tensor/индексов без явной повторной подготовки.

Два реальных прогретых Flat2×128 (256/512D), 32/32 paired episodes
точно совпали по spikes, Mesh, router, branch voltage, activation и
soma voltage. 1024 paired cortical ticks внутри 3392 evaluation
cortical ticks, 128 warm. При этом медиана full-tick wall time
исходный/prepared 0.964× и 1.001×. Никакого доказанного ускорения
whole native tick, не включаем default. Unit checks exact per-step
plateau receipt and dynamic states, fail-closed invalidation.
`M97_PREPARED_GROUPED_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
