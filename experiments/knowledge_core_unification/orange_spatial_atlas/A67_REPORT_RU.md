# A67 — continuous source geometry: перенос physical metric на другой sensor device

Новый paired WISDM источник A64 (1208 actual timestamp-aligned gyro/gravity proxy windows,51 участник), три независимых participant-disjoint split seed12401–3 (20 FIT/15 CAL/16 HELD). Phone-FIT/CAL→phone/watch-HELD и watch-FIT/CAL→watch/phone-HELD. Activity labels не входят в обучение или retrieval: оценивается численная similarity наблюдаемых waveform (32 resampled gyro-rate samples + gravity start/end + duration), не semantic identity, истинный pose или соответствие телефон↔часы одной активности. 5D continuous descriptors: z tilt before/after, normalized time, intensity, cyclic azimuth observed total angular increment. Extra actual source 4 ordered local segments ×6 signed integrated gyro vector and second-order bivector summaries `sum_{i<j} d_i × d_j`. Эти реальные измерения не извлекаются из C64; bounded scale только FIT, explicit support per segment, exact 64 prefix and 256→512 prefix. Calibrated harmonic weights selected on CAL, not HELD. Контроли raw5 RBF, raw extra descriptors, raw waveform PCA16 from FIT only, uniform local, weighted local/dense, width-only redundant bands. Nearest query excludes same participant.

|geometry|same-device pair RMSE|cross-device pair RMSE|same/cross nearest top1|
|---|---:|---:|---:|
|flat5|.3046|.3048|.062/.062|
|flat extra|.2859|.3456|.034/.027|
|uniform local64|.3429|.3462|.058/.058|
|weighted local64|.2845|.2875|.062/.064|
|weighted dense64|.2427|.2572|.060/.060|
|width-only256|.3308|.3321|.058/.060|
|width-only512|.3363|.3383|.057/.058|
|observed extension256|.2684|.3537|.043/.034|
|observed extension512|.2907|.3849|.030/.027|
|**raw PCA16**|**.0272**|**.0276**|**.727/.728**|

Raw waveform PCA16 is especially strong because target itself is observed waveform distance; no claim about semantic structure. Dense CAL-weighted64 improves flat5 pair metric across both devices, but nearest retrieval remains poor. Ordered local bivector extension helps same-device RMSE vs uniform or weighted local, **degrades cross-device and relative dense**. Additional coordinates and exact prefix do not guarantee metric benefit: physical observation distributions differ. Keep measured source information and independent read; do not activate extension merely due width. 
