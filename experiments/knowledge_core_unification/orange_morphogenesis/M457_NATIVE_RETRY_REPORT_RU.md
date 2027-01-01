# M457 — exact-call исправление подтверждено на двух физических владельцах

M453 ранее отказал seed453111 вследствие несоответствия локальной zero-copy наблюдаемому native ответу. M457 наблюдает exact DendriticTree.step call, сохраняет его фактические аргументы, prior, actual output/prediction; unmodified zero copy того же размера требует torch.equal. Симметричное измерение делается через только существующий disjoint-branch afferent span. Native runtime и Wave42 не изменены.

Два predeclared owner 453111/453121: оба завершены, 96 FIT/CAL actual ticks + 640 HELD +128 warm, 4/4 exact source-leaf address, все matched zero/teacher, fixed raw cue и physical rollback exact. 96 actual one-tick source measurements прошли strict same-shape baseline. Исторический сбой не воспроизвёлся при точном входе в native метод, без ослабления допусков. Plateau-difference counts 0.

- 453111 CAL 0.000192559→0.000191723 (−0.43%), λ=.01. GUM/PUD teacher spike interaction 0 и 0, target ranks всех nonteacher arms 31/64 и 38/64. Branch interaction −0.13588/+0.02336. Не квалифицировано преимущество content или события.
- 453121 CAL отказал все λ, analytic prior выбран; взаимодействия 0, ranks 49/64 и19/64 unchanged.
- В M453 первом отдельном owner CAL −11.93%, HELD mixed. Не суммировать это как одну полностью завершённую predeclared реализацию: инструментация была изменена после точного отказа второго owner.

Это полезное исправление причинного диагностического инструмента, не рекомендация активировать path-sensitive bridge в production. Основную проблему продолжает решать независимое приобретение роли и правильная рекуррентная передача между ролями, а не увеличение амплитуды.
