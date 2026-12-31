# M239 — различимость знака из **предсказанного** многомерного поля

Переход от raw retrospective motion field M215/M236 к M source predictor из M220/M224. Каждое FIT поле получено предсказателем, который не обучался на данном участнике (четыре source group folds); HELD — только реальное прошедшее 0,5s, оценка наблюдаемой следующей .75s. Ранг14 reliability/PCA/random выбирается на FIT OOF physical errors и геометрии, не знаках ответа. CAL ridge-regularization, 6 actor split. 144 FIT balanced source windows и 48 held balanced native-sized windows, все активные held 715 (перекрывающиеся разбиения). Знак из фактически измеренного позднего yaw — только метка supervised diagnostic / future audit, не вход в M.

| Поле | Balanced HELD | Все active HELD | Balanced shuffled labels |
|---|---:|---:|---:|
| Raw past sensor |37/48|480/715|24/48|
| Predicted M47 |37/48|528/715|28/48|
| Source-mispaired M47 |26/48|436/715|19/48|
| Damped M47 |30/48|475/715|23/48|
| Reliable14 |38/48|473/715|24/48|
| PCA14 |34/48|486/715|25/48|
| Random14 |36/48|491/715|24/48|

Прямая численная проверка предсказанного yaw sign: 38/48 и 584/715. Конкретный label probe не превосходит самый простой физический sign; высокая размерность не доказала преимущество над raw state. Но обученное предсказанное поле реально содержит больше информации на всех активных held источниках (528/715 против 480/715 raw и 436/715 mispair). Это лучше обоснованная база для native языка, чем произвольная ретроспективная проекция. M240 обучает настоящую native SLL с фиксированным BPE запросом на predicted M (только past), проверяя полностью свободную генерацию при замороженной Θ и смене M, zero, opposite, source-mispaired. Никакой yaw→token прямой записи. [KIT source](https://doi.org/10.1089/big.2016.0028). 
