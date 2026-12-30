# Blue09A — геометрическая проверка разделения ONSET/STOP на реальных read

Фиксированная train-only detached задача: 32 native train ONSET reads, rank16, 516D; найти минимально-нормовое EOS-column направление в null space этого span, которое на всех доступных genuine-prefix train STOP read сохраняет или даёт >=0.1 отрыв EOS от максимального из 50 256 конкурентов. Измерение actual score and read SHA, all-vocab rank, без реконструкции W или физического вмешательства. Heldout не fit. Контроль — постоянный положительный EOS shift, выбранный из тех же train STOP deficits (detached, не рекомендация инференса).

- Blue07 phase-capped 3281: actual STOP train28/32 held14/16; phase-null32/32 и16/16, при сохранении all48 train/held ONSET; min-norm delta0.473, median residual STOP energy0.3109. Blue08 replay совпадает.
- Blue08 content-capped 3281: actual STOP26/32 train13/16 held; phase-null32/32 и16/16 при сохранении all48 ONSET, norm0.425, residual0.3161.
- Blue08 content_stop_contrast: actual ONSET wrong6 remain (detached ONSET rank unchanged), available genuine STOP train22/26 held11/13→26/26 and13/13, delta norm0.852. Missing prefixes not evaluated or claimed fixed.
- All other Blue07 arms have no deficient genuine-prefix STOP row in train; fitted correction zero, not improvement. Feasibility constraints all pass, actual available reads exclude wrong prefix/no events.

**Key caution:** constant EOS shift also fixes those same detached STOPs without loss of correct frozen ONSET on these panels. So geometric feasibility established, not comparative superiority. The remaining failure is not a necessary overlap impossibility: actual STOP vectors retain ~31% energy outside train ONSET subspace. Native test needed because ordinary training can alter future read geometry/chemical state. The null proof is a static local mechanism, no inference output forcing. 
