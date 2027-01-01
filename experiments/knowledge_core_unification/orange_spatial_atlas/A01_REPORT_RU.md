# A01 · Continuous Hyperdimensional Spatial Atlas: контракт и первый контроль

01.01.2027. База shared HMT14 `1f7c2c91686a3701b5ee939dba569efe0181380a`,
Orange sync `36d57855d4bfa2cc2e7196b304bf870df7d077b7`.
Только opt-in исследование, без ZAP/CA3/readout, без изменения native.
Синхронизация сохранила 1027 независимых Orange-путей, 517 изменений shared,
четыре совместно изменённых файла ревьюированы и приняты (строгая проверка
типа source/role payload и epoch). Все 18423 записи дерева проверены.

## Контракт

- C — геометрическое представление, не идентичность или доказательство.
  UKC владеет наблюдением/ролью/временем/происхождением; две разные opaque ID
  могут иметь одинаковые координаты. HMCE строит typed view и локальные
  классификации, HKB проверяет пригодность текущего чтения M.
- HMT-64 — 8×8D Fourier sketch реальных 5-of-256 SDR (1,16,47,90).
  Сдвиг целых адресов точен для схемы; непрерывная фаза не является
  каноническим SDR-адресом. overlap_bounds применим только к HMT SDR.
  Предыдущие Orange M406/M415/M428 уже решают source-current module transport,
  retentive метрику и целочисленный position binding; не повторяем их как
  новое открытие. M466 доказал две последовательные нативные реплики по
  актуальному source, не свободную joint-реплику.
- Blue C (пин 6bac45c) — нормированные QR-проекции 24/24/16 и pair bridges.
  6912/6912 cleanup, 4598/4598 независимых координат сохранены;
  native C не доказал прироста, новый контекст близок к случайному.
  Реальный Blue comparator требуется в последующем тесте с общим входом.
- HMCE/UKC уже имеют протокол некоммутирующего транспорта и source roles
  (288 synthetic in-class endpoints, reverse/identity worse; не естественная
  речь). HKB13 transfer 0/2; компактное обновление reader 164→70 calls,
  без утверждения о времени/энергии. HMT14 delivery 6/10, как equal-pulse
  fixed control; 0/4 qualified local credit. Atlas не заменяет эти контуры.

## Математика и реализация A01

Для наблюдённой точки x в объявленной области, спектра Ω и базовых 32 плоскостей
C_j(x)=(cos(ω_j·x),sin(ω_j·x))/√32.
Транспорт δ — вращение каждой затронутой плоскости на ω_j·δ, а не
извлечение главного аргумента из C. При композиции сохраняется unwrapped δ.
Круговые оси — целые гармоники; прочие координаты ограничены chart bounds.
Точный prefix при 64→256→512 (отдельные блоки GEMM, без общей перенормировки).
Сходство нормируется по числу выбранных плоскостей, метрика G=ΩᵀΩ/n.
Для чистой опорной частоты с |ω|·span≤π, chord≥2|ωδ|/(π√32);
циклический фундамент использует геодезическое расстояние. Общая нижняя
граница по чистым опорам; это лишь разделение точек в декларированной области.
Суперпозиция, неопределённые факторы и источник будут отдельными типами.

Четыре размещения 64D: local 24/24/16; alternate 32/16/16;
bridge 20/20/16+8 между факторами; dense 64D (5 чистых опор + 27 mixed).
Пять координат: x,y,time,intensity,orientation (cyclic). Это authored
физическая геометрия, не обучение семантики.

## A01 — независимый компонентный эксперимент

12 seed 7101–7112; для каждого 256 кандидатов, 96 held queries, 512
независимых пар, четыре layout × 64/256/512D = 144 панели. Одинаковый
payload внутри каждой ширины, Ω FP64 1280/5120/10240 bytes.
Метрика oracle — масштабированный геодезический L2; целевое ядро exp(-d²/2).
Одинаковая абсолютная L2-доза шума .12; при ширине меняется относительная доза,
поэтому улучшение устойчивости на 512D не интерпретируется как равная память.

| 64D layout | kernel RMSE ↓ | recall@1 ↑ | noisy recall@1 ↑ | protected x-update |
|---|---:|---:|---:|---:|
| local | .5105 | .3741 | .3681 | 4032/6144 |
| alternate | .4962 | .3915 | .3898 | 3264/6144 |
| bridge | .4677 | .3290 | .3264 | 4032/6144 |
| dense | .1801 | .3030 | .3012 | 768/6144 |

Ни один layout не является победителем по всем критериям. Dense уменьшает
ошибку приближения выбранного ядра, но хуже retrieval и локальность.
Bridge не улучшил retrieval; 512D не решает качество автоматически.
1 886 976 protected coordinates побитово одинаковы; max transport error
4.22e-16, inverse 5.56e-17, 0 нарушений lower chord. 5/5 тестов,
включая exact base prefix на одинаковом batch и cyclic alias/refusal.
Raw coordinate oracle лучше всех по определению; реальная ценность C
должна быть продемонстрирована на задачах transfer/composition, superposition
и адаптации, не на реконструкции заранее поданного маломерного x.

Следующие фазы: FIT-only обучение спектральной структуры и весов, новые
комбинации/контексты, raw и реальные Blue/HMT контроли, независимые seeds,
source-bound локальные переходы и совместимость, локальные Spin(3) rotors
vs Givens с тем же effective DoF, отдельный топологический receipt.
Не утверждать source truth или native semantic benefit из этого теста.

## Источники и воспроизведение

- [HMT64](https://github.com/GitMaxer/lane1beta/blob/2e04d5ceb6527e0c5e851f79f0a442dbf6de27ad/ziwago/core/harmonic_microzones.py)
- [Frady et al., Vector Function Architectures](https://arxiv.org/abs/2109.03429)
- [Rahimi & Recht, Random Fourier Features](https://proceedings.neurips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)
- [Wilson & Adams, spectral mixture kernels](https://proceedings.mlr.press/v28/wilson13.html)
- [Ruhe et al., GCAN](https://proceedings.mlr.press/v202/ruhe23a.html)
- [Blue C](https://github.com/GitMaxer/lane1beta/blob/6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2/experiments/knowledge_core_unification/blue_zone_activation/REPORT_RU.md)

```sh
OPENBLAS_NUM_THREADS=1 python -m pytest -q experiments/knowledge_core_unification/orange_spatial_atlas/test_geometry.py
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_geometry
```
