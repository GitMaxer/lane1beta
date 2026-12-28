# Native SLL interference ledger — web research №2
**28.12.2026 · detached research only · no runtime admission**

Этот эксперимент переводит математический диагноз из внутреннего исследования №2 в проверяемый diagnostic ledger. Он НЕ тренирует живой организм online, НЕ меняет физику, checkpoint, EOS или inference. Существующий [native_full_vocab_retention.py](../../../tools/probes/native_full_vocab_retention.py) уже умеет честно захватывать реальный full-vocab native event; новая обвязка повторно использует его вместо второго независимого forward.

## Результат на одном seed

- Источник runtime: `8b062c2f1d95aae4cd34eb0c88a55b65e3a6bc44`; runtime SHA256 `ceaafb0f9aa23e2abbda6449a7440957215cd3d869b3c5a718dec931f3b2dc7d`. Новые detached-файлы при запуске были untracked, их отдельные SHA256 в start/terminal receipts. Не выдавать checkout origin за SHA новых файлов. Опубликован только исследовательский branch; ни одного изменения под `ziwago/`.
- CPU PyTorch 2.16.0+cpu, Python 3.12.16; один поток, seed 71, 4×256, 50 257 BPE candidates; exact SHA256 public GPT-2 BPE vocabulary/merges. Fresh disposable owner, no private assets/checkpoint.
- 34/34 наблюдаемых teacher позиций с реальными событиями. 18 native free-rollouts, 18/18 exact content + learned EOS, 0 eventless decisions. 191 физических тиков (включая discarded scouts; не число переходов, не wall-time) и 245.28 s. Exact terminal non-W/полного state rollback и source identity check прошли; процесс exit 0.
- A fit — detached train-only full-vocab CE, frozen 50 254 unsupported initialized columns, ровно 3 supported (green/yellow/EOS). Loss 86.89921→9.43663, не метрика живой пластичности. A до B: 6/6 точных ответов (4 train, 2 heldout). Heldout не участвует в fit.
- Первое фиксированное B train-предъявление (orange) даёт content и EOS реальные teacher позиции. Каждая рука — **ровно один** вызов текущего `_update_projector` с SGD gain=.1, decay=0, full native raw softmax, на отдельном клоне W_A. Каждая начинается с одного и того же W_A. Затем этот изменённый W устанавливается только на disposable owner для native recapture/free, после чего полностью возвращается W_A.

| B writer target | Distinct A-vs-B fixed-read pairs | A target margin change vs B | B target margin gain vs A | Max abs SGD residual | A retained (exact+EOS) |
| --- | ---: | --- | --- | ---: | ---: |
| orange (content) | 8/8 negative | −.329625…−.154200 | +.410935…+.462817 | 5.64e−8 | 6/6 |
| EOS | 4/4 negative | −.217181…−.158682 | +.393970…+.397869 | 3.64e−8 | 6/6 |

For the EOS arm, four old A EOS labels are the same target as new EOS; these are **not** negative-distinct pairs and no fictional fixed-SGD contrast is reported for them. Attribution still covers all 8 A teacher positions per arm using valid competitors. Actual recaptured native read drift was 0 in all 16 paired positions (expected under this W-only protocol), and the algebraic closure residual ≤4.39e−15. No detached strongest-competitor switches in these arms. Teacher-prefix equality does not prove free-running equivalence; the separate free rollouts are retained in the raw ledger.

**Negative result is important:** despite all 12 distinct old-vs-new fixed-read margins eroding, A did **not** forget after these single steps. B acquisition was not measured, neither cumulative B interference, online plasticity, replay efficacy, biologically realistic metaplasticity, nor general speech. The mathematical diagnostic is supported, *not* a proof of catastrophic forgetting or a proposed activated remedy. No G3 or release claim.

## What was implemented

- `tools/probes/sll_interference_ledger.py` — pure, detached NumPy arithmetic. Full registered inventory; blockwise FP64 direct dot, target rank and tie range, top rival, fixed pair including EOS and old/new top rivals. Both actual snapshots get symmetric W/read attribution, with availability separate; absent event never receives a synthetic zero margin. Does not authenticate caller provenance or reproduce runtime argmax at floating ties.
- `tools/probes/native_interference_ledger.py` — bounded fresh 4×256 CPU driver, reuses existing actual teacher capture and free-generation guards; records actual raw logits digest and observed window receipts, applies actual SLL SGD writer on independent clones, verifies exact restoration, distinguishes all-position availability and fixed distinct pairs. No `ziwago/` or default behavior changes.
- `tests/test_sll_interference_ledger.py` — positive/negative/orthogonal overlap, full 50,257-token competition including strongest unsupported last token and tie range, EOS self-comparison, eventless availability, malformed inputs, rival switch, drift closure, actual Torch rank-one writer rounding.
- [seed71.jsonl.gz](seed71.jsonl.gz) contains all 58 JSONL rows (actual native free outputs and physical receipts, 16 pair ledgers, terminal exact restore); [summary.json](summary.json) aggregates them. No private text or checkpoint bytes. JSONL SHA256 `f4368cbaa00ac0ec4026267a3e998a327bd44e5078c7d85ece0fd4d05a9ddb15`; gzip SHA256 `8172d3394cf715b80654eca3deaeb9b3200b4b6257264ddf4c02e59be2ed7a2c`.

## Reproduce

Install the repository project dependencies (CPU Torch is enough). For public tokenizer assets, provide `<assets>/data/gpt2/vocab.json` and `merges.txt` from the official GPT-2 repo, respectively SHA256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` and `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`. This runner refuses changes to either. Linux cloud run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 320s \
  python tools/probes/native_interference_ledger.py \
  --assets /path/to/fresh-public-assets --output /path/to/new-ledger.jsonl \
  --seed 71 --gain .1 --fit-steps 30 --max-ticks 3000 --max-seconds 300
python -m pytest -q -p no:cacheprovider tests/test_sll_interference_ledger.py tests/test_native_full_vocab_retention_probe.py
```

For heavy work on the user's Windows machine, follow AGENTS.md and use `tools/limited_run.py` instead of Linux `timeout`. The user machine was not used. No new spend or GPU runtime. Local cloud: 26/26 focused tests passed (11 new + 15 adjacent). Full CI/regression suite not run locally; runtime unchanged. The run is one seed and historical tiny lexical panel. Next: independent prospective seeds and an actual native owner-authorized B schedule with before-image receipts, B-only fresh control, fixed and representation drift separated, and per-identity A retention plus B acquisition. Do not select hyperparameters from heldout or activate a policy solely on this ledger.
