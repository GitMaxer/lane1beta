# A07 · Реальные инерциальные траектории HAPT

Источник: Reyes-Ortiz, Anguita, Oneto, Parra (2015),
[UCI HAPT](https://doi.org/10.24432/C54G7M), CC BY 4.0.
SHA256 archive 4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09:
тот же пин и выбор реальных переходов, что в Orange M42. 29 участников,
174 различных sensor events. Raw data не помещены в репозиторий.

Задача: из пяти заранее определённых физических summary координат
(до/после gravity z, bounded duration, gyro RMS, cyclic direction
изменения gravity) приблизить сходство реальной полной траектории
before/motion/after (576 измеренных и интерполированных значений,
6 channels ×32 points ×3 stages). Target exp(-raw trajectory squared
distance / FIT median). Это authored цель на реальных наблюдениях,
не обучение словаря и не доказательство причинности; labels используются
только для выбора предыдущего pinned набора переходов, не для обучения.

12 различных split seeds 7701..7712 (одни и те же 29 участников,
не 12 независимых популяций). Каждый split 12/7/10 participant FIT/CAL/HELD,
пары между различными участниками внутри split, 768/756/768 observations
на один split; коррелированные pair comparisons не независимые.
FIT видит только пары своего split, CAL выбирает ridge, HELD не выбирает
модель. A01 fixed spectral layouts и A03/A06 weighted on same source.
A02 raw fitted law 11/12 квалифицировался по CAL .25, один отказ
из-за несовместимой PSD law; не скрыт.

| 64D layout | uniform held RMSE | free learned | packed guard |
|---|---:|---:|---:|
|local|.35864|.18474|.26554|
|bridge|.31397|.17830|.23098|
|dense|.25323|.16030|.15983|

Raw5 fixed kernel .17574; strong fitted raw law .16955 (11/12).
Dense packed guarded beats own uniform 12/12 splits, raw5 11/12 splits,
raw fitted law 9/11 accepted comparisons (.15779 vs .16955).
Dense protected x mass .24834 vs .125 uniform, local .68575 vs .65625,
bridge .69188 vs .65625. Результат о transfer **метрического сходства**
на held participants, не семантическая генерация и не ZAP/CA3.
Mixed/local strict protection всё ещё ухудшает fit относительно free;
dense выигрывает, но остаётся глобальнее. Следующий сильный контроль:
held nearest-neighbour retrieval against full trajectory, calibration
refusal, реальные Blue/HMT только при общих допустимых input, честный
raw-law/control по полному бюджету памяти; новая независимая sensor
популяция и versioned source lifecycle.

Reproduce: obtain official UCI archive (same SHA), then
```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_hapt_atlas --hapt /path/to/uci341.zip
```
14/14 complete Atlas focused tests after A07. A07 campaign reproducible
on pinned archive; no native modifications.
