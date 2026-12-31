# M167 — source-calibrated оператор одноцелевой фразы

Реальные native BPE64 последовательности, три seed, source-disjoint lexical content. FIT/CAL авторские минимальные контрасты positive/negative/multi/unknown. Выявляются повторяющиеся численные landmark, упорядоченная анонимная content slot signature; CAL убирает противоречивые правила. Явный положительный оператор нужен для переноса: голый неизвестный content не выдаётся за положительную команду. Проверка новых лексических целей и более сложных отрицаний/смешанных форм. Это **candidate-only** грамматическая квалификация: не создаёт смысловую/физическую власть, отдельно нужен current lexical evidence и actual physical source.

### slots
- positive: {'total': 96, 'correct': 48, 'refused': 48, 'false_positive': 0, 'wrong_type': 0}
- negative: {'total': 96, 'correct': 96, 'refused': 0, 'false_positive': 0, 'wrong_type': 0}
- multi: {'total': 72, 'correct': 72, 'refused': 0, 'false_positive': 0, 'wrong_type': 0}
- unknown: {'total': 192, 'correct': 192, 'refused': 192, 'false_positive': 0, 'wrong_type': 0}

### slots_length
- positive: {'total': 96, 'correct': 9, 'refused': 87, 'false_positive': 0, 'wrong_type': 0}
- negative: {'total': 96, 'correct': 12, 'refused': 84, 'false_positive': 0, 'wrong_type': 0}
- multi: {'total': 72, 'correct': 0, 'refused': 72, 'false_positive': 0, 'wrong_type': 0}
- unknown: {'total': 192, 'correct': 192, 'refused': 192, 'false_positive': 0, 'wrong_type': 0}

Смысловая цель или действие без лексического и физического подтверждения всё ещё не квалифицированы.
