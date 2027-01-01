# A61 — действительный обученный CA3: отдельный C residual сохраняет физическую чувствительность, но не содержание

Точный stock HMT14 runtime SHA c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743 (255 Python). Три новых owners11901–3. 7 explicit supervised native lessons: «summarize the sensor record»→«motion» и 6 HAPT transition annotations→destination posture. Training only on FIT categories (no CAL/HELD participant signals or labels fed into native training), 3 waves ×140 ticks/owner =1260 actual native training ticks. Actual stock _prepare_language_query and _decoder_query, not artificial setting of memory. All3 generic query **unique active CA3 trace, norm1/resonance1, actual pole present**, fallback trace without discriminative SWR score. Two category-specific prompts ambiguous in each seed; treat this as learned memory limitation. Actual specific cue and generic cue observed under strict rollback as FIT/CAL receiver targets. Stock query frozen after actual prefill, exact post-query state/duplicate raw base. HAPT 12 FIT/7 CAL/8 distinct HELD source participants per panel. Independent source C envelope from observed signal (not learned CA3 or ZAP), CAL-selected ridge residual mapping using FIT-only observed category/context pairs, equal 33792 B adapter across weighted local/uniform/dense/flat/shuffled FIT association control. HELD label used only after forward evaluation of cue error and native first token score; no target token injection, no forced score mask or read retry.

Full actual 50 257 vocabulary, same generic raw prompt/cue, .25 equal bounded realized FP32 post-context residual; 4 actual physical ticks per arm. 1260 training+126 contextual capture+6 prefill+12 stock capture+504 physical decision=1908 actual ticks. Every branch exact checkpoint rollback, duplicated stock baselines equal. No runtime edits.

|arm|HELD receiver-cue MSE|first-token correct /24|mean target margin|source score rho|mesh rho|branch rho|changed spike-count trace /24|
|---|---:|---:|---:|---:|---:|---:|---:|
|stock|—|0|−3.131|—|—|—|—|
|weighted local C|.000579|0|−2.955|.100|−.051|.213|6|
|uniform local C|.000546|0|−2.956|.149|.006|.206|6|
|dense C|.000650|0|−2.954|.101|.108|.236|6|
|flat physical summary|.000787|0|−2.960|.292|.257|.392|6|
|shuffled FIT pairing|.001972|0|−2.997|.624|.451|.544|8|

Active native CA3 boundary is now real and inspectable. C analog cue prediction outperforms shuffled pairing numerically, but does **not** make correct first-token decisions; generic trained prior remains dominant. Even shuffled pairing preserves large physical source-distance correlation, showing why correlation is not semantic evidence; no meaningful geometric superiority to flat at physical contour. Some slight target margin improvement, not enough to qualify read. No free-response generation or learned EOS shown, no claim of native semantic learning from newly observed C. Future work: disentangle independent source read from generic learned prior, CAL bounded receiver experiments and explicit acquisition gate, without suppressing actual CA3, changing target mask, or treating analog similarity as correctness.
