# M64 — learned 64D metric on genuinely held authored formulations (negative)
HAPT [source](https://doi.org/10.24432/C54G7M) CC BY4.0. 6 splits 12 FIT/7 CAL/10 held participants. Per action four FIT formulations, two distinct CAL formulations, three distinct held formulations. Native64D BPE cue with same unrelated name nuisance. Fit ridge numeric cue→normalized measured delta, 64×64 bounded PSD input metric; alpha/ridge selected on independent CAL physical reconstruction+root objective. Identity centered same, matched random spectrum orientation separately CAL-selected. No action IDs in fit; semantic labels only authored stimuli and audit, no direct Mesh.
|arm|held unseen numeric root good/360|action audit/360|unseen raw relative MSE|qualified good/wrong/refused|unsupported accepted/72|
|---|---:|---:|---:|---:|---:|
|identity|205|98|2.60107|10/5/345|5|
|learned|188|86|4.29061|0/2/358|5|
|matched random|203|84|3.83599|21/2/337|4|
Seen formulations same held participants: action 360/358/358, seen-qualified correct root 237/253/143. **Learning this 64D metric on small grounded HAPT alone worsens unseen wording**, and CAL does not resolve semantic novelty. Native BPE cue is not a pretrained semantic embedding. Need independent lexical/semantic observations and composition; do not activate metric. JSON M64_LEARNED_CUE_GEOMETRY.json.
