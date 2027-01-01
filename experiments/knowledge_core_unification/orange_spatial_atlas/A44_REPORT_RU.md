# A44 · Actual multilingual multi-piece BPE lexical geometry

Same four PUD sources, actual GPT2 byte-BPE encoder source with observed
UD word boundary/leading-space convention. Corpus piece/word counts
EN23221/21180, DE47050/21332, FR43479/24726, JA90221/28788.
Same 64D lexical mean, fractional ordered phase (not new canonical SDR),
fusion 24 topology+24 trajectory+16 lexical, dense CCA FIT/CAL controls.
Three new encoder seeds10601..3 paired parallel splits; held alignment
rank mean top1:
| target | topology aligned | lexical bag aligned | ordered aligned | fusion aligned |
|---|---:|---:|---:|---:|
|DE|.2433|.0633|.0317|.1250|
|FR|.2783|.0650|.0417|.1617|
|JA|.0667|.0217|.0083|.0400|
Lexical source encoding does not transfer meaning merely because it
supports multi-token phase. Fusion worsens structural signal at this
budget. No language translation ability or native competence claim.
