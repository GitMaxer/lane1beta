# M137 — условное активное уточнение с учётом уже измеренных признаков
В M134 дополнительные scalar observations не всегда улучшали результат:
наивный Bayes может повторно учитывать correlated measurements.
FIT-only joint bin counts conditional on observed history, с Dirichlet
backoff к marginal (strength6). Query выбирается по conditional
expected entropy; старые измерения не переиспользуются. Independent CAL
confidence, HELD unchanged, 3 WISDM panels.

Seen/anchor top1 correct among stable:
| queries | naive active | conditional active |
|---|---:|---:|
|1|571/402|571/402|
|2|569/412|557/396|
|3|565/405|558/392|
|4|548/396|548/386|

Fixed4 568/405. Conditional не улучшил top1, despite entropy reduction
at4 .459/.574 vs naive .455/.569. Sparse joint histogram with only
FIT support insufficient; greater posterior confidence not reliable
semantic evidence. Strict CAL also fails zero held errors. 
No unseen synonym accepted, unsupported authored OOD0/36.
Conclude no default conditional likelihood; M140 CAL-selected
measurement stopping cost rather than gratuitous additional queries.
`M137_CONDITIONAL_QUERY_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
