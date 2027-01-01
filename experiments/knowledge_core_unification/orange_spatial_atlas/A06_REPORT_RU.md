# A06 · Exact compact local spectra: bounded integer repair

Floor/ceil-only balancing A05 всё ещё отказывал в local charts: active
group constraints и положительные minima не всегда совместимы с
округлением только на соседние целые. A06 разрешает ограниченное изменение
до 8 единиц [1/65536] вокруг floor, решает integer L1 correction с теми же
нормативами sum, per-plane minimum и protected mass. Независимая точная
проверка результата после решателя. 64 B metadata, положительные веса,
не меняются спектральные частоты/распределение 64D. Нельзя считать
работоспособность native или автоматически перепривязать старые C.

24 paired A04/A05 seed и 12 новых seed 7601..7612. Local 64D:
| cohort | float guarded | A05 balanced | A06 repaired |
|---|---:|---:|---:|
|paired 24|.230238|.277716|.230248|
|fresh 12|.223020|.299127|.223031|

36/36 selected packed charts без uniform fallback, 0/144 отказов
(candidate ridges), 36/36 exact guard, все integer sums 65536.
A05 fallback 6/24 +7/12; 19+9 chosen candidates реально потребовали
bounded repair. Для fresh разность float/packed RMSE .00001161.
Эти данные доказывают компактность metadata и сохранность mathematical
constraints, не физическую энергию/semantic benefit.
3/3 tests focused balanced/repair, в том числе saturated group fixture.
