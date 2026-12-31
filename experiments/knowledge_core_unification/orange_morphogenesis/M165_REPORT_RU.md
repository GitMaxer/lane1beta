# M165 — адаптивная типизированная память фактически наблюдаемых связей

Nested ID256/512/1024, role binding и integer superposition. 95 независимых CAL и 91 HELD relation query по разным source synsets, 242 целей. Полное поле и разделённый role layout при тех же наблюдаемых источниках. Candidate unbind конкурирует со всеми 107 519 идентичностями; source proof только подтверждает весь найденный набор, **не подставляет пропущенные цели**. Необходимое metadata — число текущих наблюдавшихся целей. Фиксированный размер, CAL degree allocation, CAL confidence и prospective proof-driven prefix сравниваются отдельно.

| layout | 256 exact | 512 exact | 1024 exact | progressive exact/refused |
|---|---:|---:|---:|---:|
|joint|66/91|81/91|87/91|87/4|
|split|85/91|89/91|89/91|89/2|

Joint progressive использует 66 случаев 256D, 15 случаев 512D, 6 случаев1024D; 34 816 уникальных prefix coords вместо 93 184 фиксированных1024 (62,6% меньше логических активных координат). Split 85×256D и4×512D; 25 856 уникальных координат, но отдельные role поля требуют отдельной памяти, это не экономия всей allocated storage. CAL gate+proof 86/91 joint,88/91 split. Ни один неполный decoded набор не становится фактом. 91/91 source edge withdrawal точны в каждом layout, старые candidate отозваны.
