# M304 — phase-conditioned рекурсия при равном бюджете источников HAPT

Три новых participant-disjoint панели, 108 HELD sequences, отдельный current source HKB, ordinal шаг известен в момент прогноза (не label действия и не скрытое наблюдение). В каждом budget те же FIT receipts для pooled, phase bias, temporal interaction, partial-private geometry. CAL оценивает весь observed 3-step trajectory и выбирает rank/ridge и shrinkage фаз. Отдельно full и matched one measured transition per sequence. Средние h1/h2/h3:

| Модель | Equal | Full |
|---|---|---|
| Pooled | .033286/.052609/.059728 | .028095/.044975/.048258 |
| Phase bias | .033521/.053185/.061188 | .028346/.044539/.046939 |
| Interaction | .033937/.054159/.061057 | .028793/.045237/.045394 |
| Private phase | .033766/.053762/.061364 | .028606/.044808/.045893 |
| CAL selected | .033837/.053855/.061067 | .028615/.044592/.045426 |
| Direct (per horizon) | .028095/.051399/.051163 | — |

Обогащение фазы на полном наборе source transitions улучшает третий горизонт на 5.87%, но при равном бюджете CAL-selected сложнее и хуже pooled (h3 +2.24%) и direct. Не использовать phase model как universal default. Новые измерения важнее расширения признаков. [HAPT](https://doi.org/10.24432/C54G7M).
