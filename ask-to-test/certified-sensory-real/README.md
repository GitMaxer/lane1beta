# CAM XXXV independent real SHD transfer: exact decision-certified pruning
Exact source `d5c5b7d1efab32571e7c200bf2fdb6516f836c5d`, runtime checksum fde4403d3a66..., source focused tests6 passed. This follows the earlier [real sensory shortlist failures](../shd-sensory-anchor/README.md). Source certified raw search uses conservative FP64 residual/FP16 projection error upper bounds to avoid exact full cosines without changing full-scan threshold/margin selection; **does not certify DHT-only shortlist**, no threshold tuning, no source modification.

Official public [Spiking Heidelberg Digits](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) test CC-BY4.0, archive MD5 3062a80ec0c5719404d5b02e166543b1/HDF5 SHA256 47d862... source verified. Fresh independent seeds337/347, 80 unique test recordings each, disjoint from640 prior and one another. Actual 1,347,524 source events, 28,691 in selected bins (each distinct recording counted once); one actual 10 ms event bin per utterance, first nonempty≥bin30, native 700 channels aggregate to32 or128 count groups, log1p(count)/4. Fixed raw or own per-observation mean-centered transform, same original samples/perturbations within width/condition, full source writer and read-only native Hippocampus. 64 known stores and16 novel per owner, source thresholds .75/.20 frozen from synthetic source. Two widths×two preproc×two seeds = eight actual native owners,512 actual writes. Clean/fixed per-channel gain±10%/same proportional channel drop, 1920 native physical reads for each of full-scan/half-certified/three-quarter-certified =5760 total read steps. No speech classification or language claim.

## Result: exact pruning parity under correlated real public inputs
All **3840 actual certified-vs-exhaustive native decisions match exact selected EID or abstention, returned CA3 digest, source and native CA1 mismatch**. Independent NumPy FP64 reconstruction checks245,760 upper bounds across all actual queries, min slack9.9999986e−10, max bound discrepancy3.11e−15, max exact cosine discrepancy1.55e−15, no bound violations/fallback. Full scan 122,880 hypothetically full-vector dot evaluations per arm; actual certificate still evaluates all 122,880 cheaper bounds (O(N), not sublinear).

| Source search | Actual exact full dots | Equivalent full dots saved | Zero full-dot queries | Extra index tensor bytes across8 |
|---|---:|---:|---:|---:|
| full raw scan |122,880|0|0|0|
| half projected |6,283|94.8869%|72|54,272|
| three-quarter projected |3,440|**97.2005%**|104|74,752|

Actual 1534/1920 queries stop by known-runner rejection,278 by certified margin,108 below-threshold; no wrong-known or novel selection under any arm (278 correct/1536 known admits,0/384 novel admits). Unlike synthetic source 2016/2016 accepted, real data has much lower exact identity coverage, but **exact certified search does not worsen admission safety relative to actual global full scan**. Sample summed read times full3.221s/half2.074s/three-quarter2.045s; scope setup .381/.458/.529s, tiny CPU run, no controlled throughput or GPU claim. Source raw anchor tensors retained, extra index storage not storage saving.

| Actual feature width/preprocess | Strict correct /384 known (across3 views) | Wrong known / novel |
|---|---:|---:|
|32 raw|27|0/0|
|32 per-observation mean-center|39|0/0|
|128 raw|56|0/0|
|128 per-observation mean-center|**156**|0/0|

At128 centered strict correct clean55/128, gain53/128, drop48/128 vs raw19/19/18. This is native source identity selection on real observed local event bins, not a heldout digit classifier, and no tuning. Independent multiwidth and matched common-mode effect replicates the earlier 32-group limited result; improved sensor detail and centering still leave many abstentions. Certified local pruning preserves the global refusal predicate, unlike the earlier unsafe DHT-only shortlist. No G3, GPU or default activation. [Actual source script](native_shd_certificate.py), [raw](native-shd-certificate.jsonl.gz), [independent analyzer](analyze_certificate.py), [summary](summary.json), [source tests](source-tests.txt).
