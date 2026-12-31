# P207 — Bounded recovery after actual corrected training: narrow true continuation rescue

Exact full P190 corrected trained replay on both exposed seeds, 3,059 actual physical ticks including replay training/evaluation and cap0/1/2 probes (failed initial counter runs excluded). All final cap0 raw answer/finish/tick receipts exact; 58 unchanged prior eventful windows input/full-vocab logits/source/raster bit parity across cap1/cap2. No ordinary full correct cap0 rows, so no complete-answer nonregression evidence.

| owner | cap0 correct / EOS | cap1 correct / EOS | cap2 correct / EOS | cap1 / cap2 actual extra ticks |
|---:|---|---|---|---|
|10949|0/22 / 7|0/22 / 22|0/22 / 22|15 / 15|
|10957|0/22 / 10|0/22 / 10|1/22 / 13|12 / 24|

10949 recovers 15 eventless onsets into **wrong immediate EOS**, none semantically. 10957 cap2 recovers 3 actual eventless continuations into EOS, one true complete held answer (already correct content onset); two wrong prior identities merely terminate. Actual final-zonal event at continuation window2 after windows0/1 silent verified, with 1 extra tick per window. 9 remain silent despite cap2. Distinguish timing from wrong identity: this is limited continuation mechanism, not broad acquisition/termination solution or independent qualification. No active runtime patch, default or GPU.
