# Wave18H4 — ограниченное подавление ONSET, независимый seed11279

3168 actual native ticks, exact pristine owner across all four comparisons. FIT-only lambda=.1889462362, scalar dose=.8366600265, сохранение заданной FIT энергии 70%. Fresh source CAL 5,88x относительного контраста. 

| Arm | Exact+EOS | Train/Form/Newpair | EOS | no event | W path | actual onset norm sum input→output |
|---|---:|---:|---:|---:|---:|---:|
| Stock phase | 6/18 | 2/2/2 | 18/18 | 0 | 17,426364 | 229,72→229,72 |
| Partial common | 6/18 | 2/2/2 | 18/18 | 0 | 16,700104 | 235,07→206,73 |
| Random direction, same λ | 6/18 | 2/2/2 | 18/18 | 0 | 17,384245 | 229,02→228,58 |
| Scalar energy | 6/18 | 2/2/2 | 18/18 | 0 | 16,255728 | 230,44→192,80 |

Все четыре actual arms показывают точный однообразный класс; отличие проекции не дало лучшего выражения. Мягкое ослабление сохраняет availability/EOS (на этом owner), в противоположность strong deletion adverse на 11273, но нет native improvement. Actual W path partial отличается от stock на 4,17%, от random на 3,94%; scalar отличается от stock на 6,72%. Нельзя объявлять совместную равнодозность всех arms. Сохраняется строгий no-go для интеграции представленного механизма. В дальнейшем лучше разделить read-only и native representation credit на fixed learned owner, а работу над source-aware multidimensional geometry продолжать в Wave19.
