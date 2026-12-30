# HDC238 — mixed-bit delta: modest further saving and one budget refusal
Three same archives/two seed lineages, 204 teacher receipts + 90 first score checks reverified. Mixed quantization chose bits only from 2 cross-fit TRAIN canaries per fit context. Held results measured after freeze.
| Archive, context | Logical bytes | INT8 blocks of 17 | TRAIN budget | Held certified/agreed |
|---|---:|---:|---|---:|
| raw8921 east |667|17|FAIL|3/3 |
| raw8921 north |665|16|pass|3/3 |
| raw9081 east |601|12|pass|3/3 |
| raw9081 north |633|14|pass|3/3 |
| signed9081 east |601|12|pass|3/3 |
| signed9081 north |617|13|pass|3/3 |
All 18 diagnostic held agree and individually certify the fresh FP64 winner. One of six TRAIN half-gap budgets not achieved even using all INT8; do not override this failure with held evidence. Mixed format 3 extra bytes for bit field, mean 630.7 B vs uniform INT8 664 B (~5% average saving only); in two contexts larger than uniform. Prefer uniform INT8 unless a prospective measured storage constraint warrants the extra complexity; no native gate. [Results](HDC238_RESULTS.json), [preregistration](HDC238_PREREG.md).
