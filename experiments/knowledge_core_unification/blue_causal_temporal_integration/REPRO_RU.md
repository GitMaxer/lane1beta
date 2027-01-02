# BLUE causal temporal integration: схема воспроизведения

Исследовательский код only in Blue. Базы `multidimensional-blue=4249c53230af3f932771e55227c2cc49b40412db` и `multidimensional=aa05ed1a466d3bafdaa805b7366ef921a59d864a`. Не менялись штатный runtime и общая ветка. Проверить локальный exact git checkout и original tokenizer assets по source pins из предыдущих Blue/NKB отчётов перед native runner. Никаких внешних answer/target данных в чтении, никаких приватных upstream checkpoint в репозитории. Unavailable receiver означает no semantic qualification.

```
P=experiments/knowledge_core_unification
Q=$P/blue_causal_temporal_integration
PREV=$P/blue_adaptive_synaptic_readout
OLD=$P/blue_single_physical_window
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/$PREV/component:$PWD/$PREV/role_window:$PWD/$PREV/bridge:$PWD/$PREV/temporal_relational:$PWD/$Q/component:$PWD/$Q/asap:$PWD/$Q/native:$PWD/$Q/temporal"
python -m unittest discover -s "$Q/component" -p 'test_*.py' -v
python -m unittest discover -s "$Q/asap" -p 'test_*.py' -v
python "$Q/asap/role_audit.py" "$PREV/role_window/13271.json" "$PREV/role_window/13273.json" "$PREV/role_window/13279_bridge.json" > /tmp/role_audit.json
python "$Q/component/conserved_branch.py" "$OLD/receipts" --output /tmp/conserved_branch.json
python "$Q/component/coupled_column.py" "$OLD/receipts" --output /tmp/coupled_column.json
```

Для `interop` выполнить отдельный checkout HKB Ultimate 61f35ac (не добавлять его в Blue); exact reviewed provider source pins `interop/SOURCE_PINS.json`. Orange/Purple/Yellow positive live e2e остаются не проверены. Дополнительные команды — в отчётах каждого направления. Проверки `SHA256SUMS` в соответствующих каталогах, все итоговые XZ архивы lossless. Physics receipts содержат только результаты собственных safe test fixtures, а не private receiver данные. Прогоны `component/` отдельно от `native/`: даже если используют реальные core классы, их sample-ticks нельзя суммировать с фактическими прогонами Flat. CUDA не обнаружена на данном облачном хосте. Никаких GPU/Colab runs не заявлено.

Если актуальный общий HEAD сменился, не перезаписывать Blue: сначала сверить source pins и additive diff, затем повторять независимые квалификации; не переносить спонтанно default gates. 

Публичная нативная проверка агрегатов (архив 13289 сжат без потерь):
```
xz -dc "$Q/native/13289.json.xz" > /tmp/blue-native-13289.json
python "$Q/native/verify_native_equal.py" "$Q/native/13283.json" /tmp/blue-native-13289.json --output /tmp/blue-native-metrics.json
```
SHA256 исходной JSON находится в `native/SOURCE_SHA256SUMS`; manifest опубликованных файлов — `native/SHA256SUMS`.
