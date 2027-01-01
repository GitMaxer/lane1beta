# Wave21 — независимая проверка нового HMT-64

Актуальная общая multidimensional `33382acde4fa939c14cbcc735f21fd9a70aabfa2` добавила opt-in HMT-64 (`ziwago/core/harmonic_microzones.py` и новый метод в `ziwago/core/sdr.py`), не меняя штатный путь. Blue синхронизирован с этим commit; выполнявшиеся ранее native прогоны закреплены на прежнем точном runtime и не приписываются новому HMT. Для HMT использована отдельная точная копия файлов по Git SHA, поэтому нет смешивания с работающими процессами.

## Результат независимого CPU теста

Python 3.12.16, Torch 2.9.1+cpu, NumPy 2.3.5. Команда `python -m unittest discover -s tests -p test_harmonic_microzones.py -v`: **15/15 PASS, без skip** (1.750 s). В том числе ранее ожидавшийся `test_actual_native_encoder_capture` с реальным Torch encoder. Лог в `hmt64_actual_tests.log`.

Дополнительно использован настоящий GPT-2 BPE vocabulary 50 257 из уже доступных авторизованных assets; точные SHA проверены. Два независимо инициализированных `CompositionalVSABPEEncoder` seed11303/11317, в каждом 256 base, 768 composite, два out-of-vocabulary пробных ID, всего 1026 реальных canonical address rows. **2052/2052** фактических адресов совпали с `_token_bins`; исходное legacy `compile_cortical_table`, веса, base addresses, hashed SDR state и Torch RNG остались побитово неизменны. 2052/2052 векторов нетронутого модуля exact, fresh cyclic operator L∞ error ≤4.24e−16. 32 768/32 768 реальных попарных per-module overlaps попали в математическую границу; ни одна граница не была точной (средняя ширина ~4 из пяти активных адресов). Дополнительных точных алиасов harmonic sketch в этой ограниченной выборке не найдено; глобальная уникальность и семантическая идентичность не доказаны. Отдельная компиляция ~236–261 ms против ~269 ms legacy в этих панелях; нет утверждения ускорения организма. Native clock/ticks = 0, никаких изменений learned weights.

Вывод: opt-in native-address capture и mathematical transport подтверждены реальным Torch BPE encoder. Это укрепляет механизм позиций/локальных вращений; 8D Fourier sketch остаётся lossy. Не заменять native w_proj или decoder незаметно. Следующий квалифицирующий шаг — парная actual native CA3/Mesh probe через авторизованный адаптер с matched control; текущий час Blue использует свой уже квалифицированный reference lens, не подменяет его HMT без испытания.

Воспроизведение нового теста: `python -m experiments.knowledge_core_unification.blue_wave19_context_source.audit_hmt_actual_bpe --assets /path/to/data/gpt2 --out receipt.json`.
