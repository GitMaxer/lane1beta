# M404–M408 — перенос скрытого действия, HMT native source, точный поиск и композиция

## M404 — результат zero-shot transfer в старом изолированном нативном кандидате

M403 полностью исключил target action measurements из FIT/CAL. Шесть заранее заданных consecutive split seeds: 4 квалифицированы и запущены реальные малые Flat 2×128, 2 отказа до нативных тиков. 28 HELD случаев, 3472 actual test +256 warm ticks. Это прежний M263 **Wave19** candidate (233→235 source files, SHA 87de8c34...→f0102d09..., torch2.14.1+cpu), не новый HMT runtime.

Фиксированы cue, Theta, RNG/from snapshot; actual target образует privileged teacher trace только после вычисления полей. Exact inferred inverse current participant measurement, two-hop sum, wrong same-person real measured edge, population inverse (FIT observed partner), neutral; norm1. 28/28 exact replay. Средний field cosine / branch MSE / spike MSE:
- reverse .75227 / .17797 / .0001744;
- composed .54924 / .29055 / .0001918;
- wrong measured .43591 / .48398 / .0007935;
- population .77355 / .17053 / .0001046;
- neutral .45639 / .39118 / .0003749.
Reverse field физически ближе teacher по branch 19/28 vs wrong,18/28 vs composed,19/28 neutral, но лишь7/28 vs population. Reverse 7/28 branch bit-exact vs teacher, population5/28; spikes одинаковы с teacher 24/28 в обоих. Dose max mismatch unit fields <4.85e-7 except wrong downstream .259%; no energy measurement. **Нет выигрыша над сильным population inverse контролем**, несмотря на верную топологию и перенос прежде неизвестного действия. Не утверждаем свободную генерацию или native semantic benefit.

## HMT sync / M405: реальные BPE/UD данные

Общая ветка 33382ac HMT-64, Orange merge ac0bfb8; tests CI обоих отклонены **до исполнения** Wave42 source qualification (unreviewed CRITICALITY native runtime package/consumer bytes: sdr.py и новый harmonic_microzones.py). Синтаксис зелёный. Не изменяли gate или reviewed digest. Новый native source отдельно от M404. Локально 15/15 HMT unit tests включая actual Torch enc capture прошли.

[Morphology source UD English-EWT r2.18](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.18) CC BY-SA4 annotations; SHA d68e06122a702464c613076523d56740f047e5bbe89dd90ec32737e04d952143; pinned GPT2 vocab/merges. 3 actual native encoders, 8392 captured rows, exact weights/RNG unchanged; 768/768 artificial cyclic shifts of actual address sets exact (not linguistic operations). 408 HELD annotated plural/past/gerund/comparative pair panels, split by lemma and exact addresses within role; **0/96** module laws qualified at exact 5 or approximate4 overlap. Paired morphology vs different lemma cyclic shuffle strict wins HMT347/408, legacy356/408, exact sparse368/408 (+22 ties). This is association, not proof of semantic roles. End-to-end sample native capture .727–.745s, legacy .656–.689s, so HMT synthetic kernel speed does not establish native capture advantage.

## M406: alias/source-local lifecycle before HMT transport
Independent local FIT/CAL raw address pair witnesses per module: renaming or modifying another module cannot manufacture a second observation. Strict exact shifts only; externally supplied provenance/group not authenticated. Actual native BPE source rows (3 seeds), selected 49 distinct local addresses for artificial clean transform; 384/384 transported module address results exact, 3/3 local aliases refused, 21/21 other modules qualified, 3/3 local withdrawal refused, 21/21 unaffected receipts and 3/3 unaffected whole frames exact. 2/2 tests. No linguistic shift evidence.

## M407 exact sparse overlap search (not semantic retrieval)
Three full GPT2 vocab native captures, each 50,257 rows. uint16 inverted local postings + immutable canonical source address witness; exact deterministic top16 ties. 96 queries, 4,824,672/4,824,672 exact row scores incl bitset control, 1536/1536 exact top-k. Full source capture13.1–14.6s, prepared index .073–.115s. Score median direct37.99–40.88ms vs postings .308–.312ms (123–131×); strong uint64 bitset2.98–3.72ms (9.66–11.92×). Top16 bitset4.24–5.33ms vs postings .722–.791ms (5.87–6.74×), same witness confirmation. Logical memory addresses2,010,280 + ids402,056 + postings4,020,560 + offsets8196 =6,441,092B, bitset alone12,865,792B. Address-only 40B/token remains smaller; HMT floats not used as authority. New source generation invalidates request. 2/2 tests. Not full-organism or GPU acceleration.

## M408 detach exact ordered BPE prefix factoring
Preserve ordered source witness and native collision probe; cache shared prefix modular accumulators, rolling hash, native batch learn=False hash tail. Fallback calls actual native owner. HMT geometry from canonical addresses. 3 independent seeds, 15,360 actual captures (4096 distinct+1024 explicit repetitions per seed), 614,400 exact address entries and 983,040 exact float32 coordinates; weights/RNG unchanged. Once source snapshot exists, same capture HMT path 1.26–1.33s→.259–.278s (~4.61–5.07×), prefix modular recurrence calls 26.1–26.3% lower; source tree pin + exact native hashed tail. One tiny real native test fallback/repeats/stale source, pass. No production activation; runtime source still shared exact, qualification awaiting independent review.
