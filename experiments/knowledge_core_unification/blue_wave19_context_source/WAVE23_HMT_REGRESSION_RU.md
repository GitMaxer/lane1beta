# Wave23: независимая регрессия HMT4–HMT7

Исходный multidimensional: `d07964765cabd72ce23a1c83b70010fa97568e06`.
Blue sync: `cd27d8260f40d15b18a699e8242443a6de7712a1`.
24 пути из четырёх новых коммитов перенесены без пересечения с 244 собственными изменениями Blue. Содержимое 23 тестируемых не-CI файлов проверено Git blob SHA.

На CPU PyTorch 2.9.1+cpu запущены четыре независимых suite:

- `tests/test_threshold_harmonic_plasticity.py`
- `tests/test_contextual_harmonic_atlas.py`
- `tests/test_predictive_harmonic_composition.py`
- `tests/test_adaptive_harmonic_planning.py`

**36/36 PASS**, без skip, в том числе четыре native-backed теста на малом Flat (HMT4 sweep, HMT5 preceding Mesh context, HMT6 eight-arm three-window, HMT7 fresh-state rollback). Лог: `wave23_hmt4_7_tests.log`. Использован точный `tiny_core` и `small_moe` из исторического теста `test_v19_spiking_language.py` (blob 2d732b3f…, как в Wave22), с прямыми каноническими импортами вместо недоступного training compatibility import; ни одно утверждение теста не изменено. Это независимая проверка текущего контракта, не доказательство положительного нативного обучения или G3/T4.

Репродукция в полной штатной копии: `python -m unittest discover -s tests -p 'test_*harmonic*.py'` (включает дополнительные suite); выбранные четыре suite в данном прогоне запущены отдельно. Default runtime не менялся.
