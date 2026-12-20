# V4 report erratum, issued during V5

The V4 `DECISION.md` sentence saying “zero preparation ticks” was incorrect. The V5 independent archive review found **96 physical preparation ticks across 48 sequences**. What was zero was the number of active/final winning Mesh sources: zero winner ticks and zero non-silent source cells. The intended conclusion is therefore “preparation elapsed but delivered no active Mesh signal,” not “the preparation phase did not run.”

The corrected V4 first-position accounting is also recorded here for clarity: across 36 positions on the three supported seeds, 34 had an event and 30 had a nonzero order block. `span` yielded 14 correct, 11 wrong-subject, 9 out-of-subject-class, and 2 silent; `full` yielded 9, 11, 14, and 2 respectively. Zero-vector or missing-event cases do not explain all errors: distinct nonzero masked Mesh vectors are present in other first-position records. The two observed cross-target collisions on the fixed `train:0` family are localized to seeds `20264000` and `20264003`, but they do not justify a global claim that all failures originate before the readout.

The original V4 evidence ZIP and its manifest are preserved byte-for-byte; this erratum corrects interpretation without rewriting the accepted historical package.
