# P28 — V20: завершённый инфраструктурный повтор, exposed seed 4057

Замороженная спецификация V20, исходный состав источников и порядок рук не менялись. Первая попытка (P26) потеряла транспорт до первого обучения: архивированы 31 строка, 18 890 196 байт. Полный повтор был единственным повтором по инфраструктурной причине, root подтвердил exit 0. Первые 18 890 196 байт нового raw точно воспроизводят весь P26 (SHA 1a2baed7caca3996a9e00ed39859d31ad217ec5d1dfc0f758dad1f891f20e166); это не независимый seed и не скрытый научный перебор.

## Результат

Замороженный native audit: COMPLETE, structural PASS, ноль structural errors, restored same owner, actual W-path matched. **Strict held acquisition gate FALSE**. Это завершённый отрицательный результат для специфической пользы адаптивного ролевого оператора, а не для многомерной геометрии вообще.

| Рука | Held free exact /24 | Обе стороны пары acquired /12 | Train free exact /8 | Actual rounded W-path | Scored / eventless train positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| source cue | 18 | 8 | 6 | 38.10726958 | 135 / 9 |
| common cue sham | 15 | 5 | 5 | 38.66137370 | 138 / 6 |
| fixed factorized | 18 | 6 | 6 | 38.12207105 | 138 / 6 |
| adaptive factorized | 18 | 6 | 6 | 38.24105217 | 133 / 11 |
| deranged factorized | 21 | 9 | 7 | 38.12283406 | 137 / 7 |

360 actual native lessons, 3600 train ticks, 720 writer positions, 330 actual free observations, 2383 free physical ticks, 659 actual full-vocabulary/eventful score arrays. All five arms receive 72 lessons/720 ticks/144 writer positions. These are native CPU measurements, not energy, GPU or independent multi-seed efficacy. Source cue is the direct comparison arm here, not a contemporaneous unmodified stock arm. No claim of semantic abstention from the unknown-source refusal alone.

## Independent mechanistic qualification

Before learning, fixed/adaptive and fixed/deranged actual free evaluation each match on 32/32 same source/query: outputs, full ranks/scores and receipts, physical events and owner/W/sidecar. In every 72-source matched training query, identical raw first input and identity anchor were observed; adaptive has the same assigned role key and role statistic digest as fixed 72/72, while deranged has 0/72 keys and 4/72 statistic digests equal.

Despite equal underlying input/anchor, actual delivered q differs. Adaptive vs fixed median L2 delivered .05094, selected q .05037; deranged vs fixed .05361, .05361. Both comparisons preserve actual selected row indices 72/72 but selected q and poles only 28/72 exact. Actual physical input frames exact 28/72, physical Mesh exact 4/72, spikes exact 41/72 adaptive and 37/72 deranged; entire actual preparation event receipts exact only 4/72. Thus the learned geometry reaches actual native preparation rather than being inert. Role/identity overlap remains near numerical zero; nevertheless adaptive does not improve the strict endpoint against fixed or source cue, and derangement beats adaptive. Similar movements under the control deprive a semantics-specific causal conclusion. Descriptive paired mechanics do not establish which physical difference caused the acquisition difference.

## Reproduction and limitations

All raw receipts retained losslessly in 17 ascending gzip parts. Concatenate and decompress; compare exact raw 253,300,605 bytes, 6652 newline records, SHA256 43f24ddba452497569aed0a4fbaccb126a38d2aa5b8b7ed62782ed65ae2270f8. The packer independently read back each persisted part and verified reconstructed bytes/lines/SHA. Run the exact frozen engineering audit with pinned donor preflight and official GPT-2 vocabulary as specified in V20 protocol, then run `analyze_v20_chart_mechanism.py RAW --audit V20_4057_INFRA_ACTUAL_AUDIT.json --out NEW` (see script CLI). Raw archive is authoritative; supplementary audit does not replace frozen qualification. Original raw and P26 unchanged. Exposed single seed, no independent replication, no main changes, no release authorization.
