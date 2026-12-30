# P14 — независимая верификация Ask Wave5, phase+slack, seed3679

**Положительный результат одного seed подтверждён независимым разбором raw.** В этом приобретённом owner phase+slack сохранил каждую из 24 ранее освоенных A-инстанций и правильно свободно выразил 12/24 B, при практически равном фактическом W-path двух контролей, каждый 21/24 A и 0/24 B. Это не квалификация полноценного ядра: строгий A24+B24 не пройден; один seed; нет доказательства автономного распознавания роли или общего эффекта геометрии, GPU не проверен. Не включать в default, не продвигать через прежний P9. P13 strict-v2 требует полноценные matched cohort, provenance, typed native receipts, независимые seed, joint efficacy и retained source instances. При отсутствующей полной квалификации решение NOT_QUALIFIED; не формируем искусственные недостающие записи.

## Независимость, provenance

- Raw 164166714 bytes, 7151 rows, SHA256 43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e. Две опубликованные части gzip проверены по SHA256, независимый cat|gzip -dc|sha256sum восстановил совершенно тот же raw SHA. Не копируем гигантский raw в этот пакет.
- Script audit_phase.py не импортирует исходный Ask audit, native runner или owner; только замороженные P11 typed hash/tensor helpers. Проверены 51 уникальная входная строка и 51 фактическая BPE последовательность, точные spans, split, source ID, inferred-from-source declared role, teacher target joins, literal A, скрытый B цвет отсутствует во входе и BPE. Actual raw/BPE наборы не пересекаются со старым завершённым seed3677b (его исходный raw SHA02c91b3fe4b36436774319909803c993dfab52b287c9a2efd7adc1fc7fdfb7ba). Это не повторное вычисление BPE из словаря; архивные BPE bytes проверены против actual stimulus receipts. 
- Role/label mapping source declarations: Martin→cyan, Andrew→ivory, Samuel→navy, Vincent→plum. Каждая B ассоциация обучалась через нативную цель, не выдаётся за скрытое знание из заданной извне роли. Нативные A/B teacher, CA3 source/row, training trace, target/STOP, actual writer source slots строго соединены, held sources не записывались в обучение. Отрицательные источники без authority.
- 4/4 arms: точные acquired owner, sidecar/RNG и clock960 при входе и восстановлении; bank digest при восстановлении, terminal exact original owner. W native writer hash chain точна; hash writer A last equals each B first. Отдельный anchor W hash другого формата, не сравнивается ложным прямым равенством. Training arms each96 lessons/960 ticks, A96 likewise. No native owner executed here.

## Измеренная represented dose

Скаляр W-path фактически применённого FP32 W update (не requested norm), совпадает побитно между двумя зарегистрированными receipt fields в каждой из 768 B slots. Это проверка scalar+hash lineage, **не реконструкция самих W matrices или error vectors**, полные дельта-матрицы/вектора не сохранены. Calibration: actual ONSET31.307822734117508 STOP8.356776194646955; fixed .65 target ONSET20.35008477717638 STOP5.431904526520521.

| Arm | ONSET actual | STOP actual | Total | A exact | B exact |
|---|---:|---:|---:|---:|---:|
| slack |20.350082787248198|5.431902528535943|25.78198531578414|21|0|
| phase |20.350082776628394|5.43190252553876|25.781985302167154|24|12|
| sham |20.350082778651085|5.431902537929886|25.781985316580972|21|0|

Exact total spread 1.44138e-8; actual per-phase/total thresholds .0002 or 1e-5×target. Prefix offers and actual reference slots checked exactly. Sham 94 scored onset positions; independent recomputation of 4 SHA-derived distractor indices per lesson+position excludes teacher and EOS. Recorded local angle max error7.16e-9, norm relative max2.927e-8; dot bound1e-10. This verifies local receipt claims; no exact tangent-vector reconstruction due to absent raw full vectors. Equal dose does NOT imply equal temporal path: slack 15.059884/10.722101/0; phase16.023235/9.758750/1.36e-8; sham15.157877/10.624109/0. Onset/STOP scored slots 91/69,90/75,94/83 respectively, despite same teacher slots. Thus contrast treatments differ in dynamic trajectory, physiology, and timing; no isolated causal proof for phase-error geometry alone. Equal total W-path isn't equal energy or native tick dynamics.

## Native expression and physical availability

209 actual panels, 1587 physical eval ticks, 350 full-vocab 50257-score FP32 arrays + exact decoder read typed SHA join, 14722 tensor payload hashes. All350 decisions eventful by actual native window, no eventless decisions. Full-score argmax matches selected native token, actual receipt digest/vocabulary digest, exact decoder prefix/tick window, genuine learned EOS. A pristine all24 source instances eventful incorrect; all24 exact after A96. Both controls lose identical three Vincent source instances:
- heldout-1-1-giver-2
- train-1-1-giver-0, train-1-1-giver-1
Phase loses zero. Both controls B24/24 genuine immediate EOS, not eventless absence; phase B24 first events all present, none immediate EOS. All final windows in A/B every arm contain actual positive spike and actual zonal final index on **at least one** constituent physical tick. Last individual physical tick may be recurrent-only even though native window eventful; A last-zonal counts slack18/45, phase24/48, sham33/45; B slack3/24, phase27/48, sham21/24. This independent physical distinction matters: native availability is defined by a multi-tick window, not simply the final frame's instantaneous spikes. No inference of physical causes from these counts.

Phase exact B only navy/plum 6 each (four independent held total); cyan/ivory remain wrong. Only eight B-held were actually observed before B learning, all8 eventful incorrect, so strongest source-level learned evidence is four of these same exact held rows now exact+EOS. Remaining eight positive B train instances are native free post-training scores, not individually pre/post observed acquisition. All A old source-instance retention is individually joined. P13 hard typing forbids treating unknown pre-B history on the other16 B sources as false or true. Control rows same cohort/expected outputs, full score and physical receipts. These are learned associations conditional on supplied witnessed role and native teaching; no hidden-role inference claim.

Reproduce from repository root with exact archive reconstructed:
```bash
OPENBLAS_NUM_THREADS=1 python experiments/knowledge_core_unification/blue_hmce_performance/P14/audit_phase.py /path/fresh3679.jsonl --prior /path/fresh3677.jsonl --out /tmp/3679.audit.json
OPENBLAS_NUM_THREADS=1 python experiments/knowledge_core_unification/blue_hmce_performance/P14/test_audit.py /path/fresh3679.jsonl
```
Five independent adversarial panel tests pass. Prior failed seed remains separate. seed3681 must be separately assessed after terminal, not folded into this frozen result.
