# M112 — рост 256→512 физических M-афферентов без разрушения старой области
В M109 свободное подпространство ограничено. Проверяем прогрессивное
расширение реальной проводимости. Независимый 512D chart с тем же
registry, 64D cue и raw frame должен выдать source receipt с тем же
proof и directed chart, иначе расширение запрещено. Fine residual:
разность интерполированных coarse/fine прогнозов в физических единицах
на 41 середине coarse-интервалов ×6 каналов, pad десяти координат.
Не используем истинный post-frame при запросе. Старая 256D нормировка
не меняется; новый 256D слой имеет собственную ограниченную амплитуду,
нулевые начальные synaptic weights и учится только на новой области.
При неактивном residual реально исполняется прежний narrow native step,
а не padded GEMM (FP32 roundoff). Это детаченный тест, не production
growth/serializer.

2 warm Flat2×128, seeds86101/107101, 128 warm +1280 evaluation
cortical ticks, 4544 local branch measurements/updates. Old held
spikes, Mesh, branch voltages **точно 8/8** у обоих расширений
даже после обучения ненулевых extra weights. Старая θ-prefix
побитно неизменна. На новой области:
| seed | before growth V MSE | fine residual | same-budget duplicate | 256 analytic guard |
|---|---:|---:|---:|---:|
|86101|.2934|.2102|.1517|.1095|
|107101|.6232|.4524|.4249|.2305|

Рост обеспечивает путь для новых physical afferents и более строгий
old-voltage parity, но **fine residual не превосходит duplicate**
и проигрывает существующему 256 guard по local teacher fidelity.
Дополнительная размерность/ресурс не оправданы здесь, где еще имеется
свободная емкость. Следующий тест должен активировать рост только
при измеренной насыщенности gradient complement. Не заявляем, что
512 автоматически лучше 256 или что автономно открыта семантика.
Связь: https://openaccess.thecvf.com/content/CVPR2023/papers/Liang_Adaptive_Plasticity_Improvement_for_Continual_Learning_CVPR_2023_paper.pdf
`M112_RESOLUTION_GROWTH_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
