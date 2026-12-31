# M16 — проверка живого BPE-derived observation geometry, отрицательный результат

База 54e41ae (M14/M15; shared Wave15A). M14–M15 демонстрируют
изолированное физическое влияние актуального M, но их VASA observation
view относится к авторскому синтетическому сенсору, а не к actual BPE.
Проверили непосредственное приобретение A chart на реально наблюдаемых
64D token sequences (native GPT2 tokenizer + CompositionalVSABPEEncoder).

Четыре equal-input представления без token IDs, ground-truth роли или
ответа как признаков: stock_analog, ordered pair geometry, repeat topology,
position MAP (фиксированные sign/permutation by relative position).
3 independent seeds, source-disjoint fit/cal/held names + verb families.
Два independent contrast режима (easy unique mentions vs hard similar
structure/stative). 24 joint ExperienceCore acquisition panels, каждая
24+24+24 raw external observation sources. Geometry label не превращается
в observed fact; отдельный external HKB observation packet привязан
через raw receipt. Encoder micro-weights/projector/bins неизменны.

**0/24 qualified A birth.** 18/24 fact-only: 1296 valid source
registrations (одно свидетельство на event; НЕ 1296 подтверждённых
фактов). Stock_analog и position_MAP: обнаружен component, но radius
не прошёл независимую calibration (12/12). Ordered: 6/6 no dense fit
component. Topology: 6/6 транзакций полностью отклонены duplicate/familiar
observation guard; повторяемое 64D состояние не покупает новый
геометрический ранг. No false semantic read and no native activation.
Held true source data здесь не публиковались: при отсутствии A route
проверять trajectory как будто она доступна было бы ложным успехом.

Independent flat nearest fit-view threshold (same calibration positives
and controls): ordered easy 45/72 held, hard 8/72, zero false on those;
topology easy 67/72 held, hard 0/72, zero false. Stock analog and
position_MAP offer little reliable coverage (and two OOD admissions
overall). **Никакого превосходства HDC A**. Hard semantic contrast
разрушает полезность структурного routing, даже когда raw feature
истинно получен из BPE.

Wave15B параллельно разработал InvariantAtlas именно для совпадающих
64D views без нового rank; Wave15C — source-qualified RoleFrameChart
для известных frame families. Нам не следует искусственно добавлять
jitter к дубликатам или ослаблять калибровку ради coverage. Следующее —
сверка Orange с Wave15B/C и независимая qualification A/B через
реальные source-grounded typed frames, либо проверка matched sham
перед stronger physiological claim. Этот отчёт сохраняет отрицательную
границу raw BPE acquisition.

Reproduce:
    python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_bpe_geometry_acquisition --assets <GPT2-root> --out m16.json
