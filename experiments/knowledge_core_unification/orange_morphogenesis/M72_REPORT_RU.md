# M72 — направленные физические роли начального и конечного состояния
Wave16 6358798, HAPT [source](https://doi.org/10.24432/C54G7M), CC BY4.0. Two 64D role states and shared 256D supervised physical projection (detached diagnostic, not native Mesh readout). Train on actual paired measured before/after, loss absolute+signed delta+swapped contrast. No action category target. 3 splits independent participants12 FIT/7 CAL/10 held,72 distinct physical FIT events per split, four authored formulations per event (not independent observations), held new templates, separate held synonyms (not observed in action FIT), same person data only within role.
|arm|new templates positive direction/720|seen templates/720|unseen synonyms/720|new template signed MSE|
|---|---:|---:|---:|---:|
|bag|379|403|98|.006425|
|native linear|361|398|375|.007246|
|ordered|408|720|365|.006028|
|shuffled physical FIT|355|363|356|.006402|
Ordered learns actual directed effect on seen templates (mean cosine .864, vs bag .035); new templates nearly chance, syntax generalization insufficient; new synonyms not learned. Direct physical probe not organism speech. JSON M72_DIRECTED_ROLE_GEOMETRY.json.
