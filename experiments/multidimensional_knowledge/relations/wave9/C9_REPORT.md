# C9 — observed trajectory equivalence from noisy sensory operation cues

Detached standalone synthetic hosted JS, not native language or semantics. Grounded raw two-dimensional F5 sensory state and observed context scope. Source producer acts on synthetic physical operator but learner receives only noisy measured 10-dimensional signal, actual before/after raw sensory coordinates and identities; no operation symbol in model input or actual event record. Cluster raw train signals (bounded distance, diameter, source support), learn local exact affine map from actual ordered transitions, independently qualify using actual distinct source IDs. Heldout render template is never used in training/calibration. Source IDs split train/cal/test, actual chronological event object and exact endpoint receipt checked; source object is a trusted synthetic adapter, not security against arbitrary producers. Prediction uses raw request/start only, never actual endpoint. Equivalence is a separate retrospective certificate: independent actual same-context/start receipts; all credible composed matrices must agree globally within learned operator model; and both actual endpoints must match predicted endpoint and each other. Not natural-language paraphrase or proof of universal physical equivalence.

C9 initial seeds281/283/293 produced 6 raw clusters, 12 qualified local maps, 600/600 unseen composition, ambiguous inputs refused150 vs nearest forced errors72. The initial out-of-support case used a fabricated evaluation-only modified request, not an actual observed source signal; retain as rejected diagnostic, do not claim physical observation. C9b uses actual source-produced out-of-support measurement, exact issued full-path receipt identity, and fresh seeds307/311/313. Adds a separate measured cue family with identical learned physical identity map, so multi-candidate agreement is tested positively, not just refusal.

## C9b actual results
- 7/7 raw clusters and 14/14 qualified local maps in each seed; 18 distinct train source episodes, 10 calibration source episodes each, independent unseen render2. All cues measured; op labels present only in private synthetic generator.
- Unseen composition600/600 algebra and nearest-centroid algebra; exact canonical path table0/600; raw nearest actual trajectory embedding3 correct,12 wrong,585 refused. Ordered predictions300/300 vs path table84/300.
- Ambiguous competing a/b signal: credible-consensus refuses150/150; forced nearest-centroid algebra77 correct,73 wrong. Ambiguous measured id/id-alt (two credible distinct clusters, same map): consensus150/150 correct. Actual out-of-support sensor150/150 refuse.
- Positive trajectory equivalence450/450: independently observed inverse paths, identity alternative, and two-candidate same-map ambiguity. All 600 negative pairs refused: noncommutative order, coordinate role swap, competing ambiguous map, different observed context. Endpoint-only strong baselines can accept coincidence: path-table/raw nearest17/150 false role-swap acceptance, nearest-centroid algebra endpoint-only30/150. Forced nearest endpoint-only77/150 false competing ambiguity equivalence. Path table has no unseen inverse/identity equivalence generalization.
- **Critical negative:** physically different b rendered with exactly same actual measured signal as a, 150/150 wrong predictive outputs from both algebra variants; actual endpoint evidence exposes all150 and equivalence refuses. But hidden physical identity operator rendered as a gives same actual endpoint on30/150 fixed starts; observed equivalence condition accepts30/150, while operators are globally different and120/150 predictive outputs wrong. This is not a semantic acceptance; equality of learned candidate maps and one actual endpoint cannot prove unseen operators absent. Conditional learned-model equivalence only; refuse universal/open-world equivalence if independently discriminative observations unavailable.

17/17 actual focused checks, C9b full repeat exact. Hosted V8 under one second actual entrypoint computation, no native/OS RSS claim.

## Durable artifacts
- C9_initial_reference.js, SHA256 f921bbdff18bb231a73a3708d4ffd4ee1f2d46ddd6501064df21ea35c99bf0a7, 14203 bytes
- C9_initial_evidence.json, SHA256 0120d4479c69beecfab9b8d6ed524dcd56dfd5b9be6528638de218f2b61702f8, 31061 bytes
- C9b_reference.js, SHA256 5ff6d099a339b0e4f830459e57776b2f16c080afc55888cfe8e00b1a18469c98, 15528 bytes
- C9b_tests.js, SHA256 3ab6bdeba070e239da68d23ff9920e138fb623fd2c5f6a0d2885c8e99bcd3c3d, 2526 bytes
- C9b_evidence_307.json, SHA256 b1e5f538113823040ba32fec6943d292f3e8a14406b3f3b72fe4e66e52b3b008, 16760 bytes
- C9b_evidence_311.json, SHA256 26b1a47f7eacc1a7a1641c13ac251b4ad45d26d8b842b99e7a0495de600b4ab6, 16758 bytes
- C9b_evidence_313.json, SHA256 87b1655b6e188d02f9fd74ab3a8a4a62bf25bc6841f3a83df0cfe4dddc1d275a, 16757 bytes
C9b complete compact result originally exceeds note limit, losslessly split by seed. Reassemble object with seeds[307,311,313], scope:"detached synthetic learned raw sensory cue, no symbolic operator at inference", runs:[307,311,313], JSON.stringify in that exact property order; complete SHA 16ece766ea945210b2cf770e650f60f8f0c9b292402f4490ec05e561bf304015.

Raw deterministic independent same-source replay, all actual train/calibration raw measured trajectories and bounded sample heldout requests/endpoints. These are replay receipts, not original full per-case test traces. Each event array [u,v,before,after,signal] in actual chronological order; parent record contains observed source ID/context/start/endpoint. No symbolic op in raw receipt.
- C9b_raw_307_train.json, SHA256 f46fabfe69cea3102ca9264f02f08c438f2f93ac4d974e54a32dfbf5c1e422e7, 31716 bytes
- C9b_raw_307_cal.json, SHA256 475767425de53311c588efb9de34e2b59fe1f0b5e343f3aeb2e146a16f853af0, 23750 bytes
- C9b_raw_311_train.json, SHA256 a1fba87323cddfeb0f77c61cada4beaa1b2a3cec61e76275e7d35b0db6c0a48a, 31633 bytes
- C9b_raw_311_cal.json, SHA256 fa5ce23a2e0bb587c5c540c5087c47f640c093ba0655ff3734e51fa8309abad7, 23644 bytes
- C9b_raw_313_train.json, SHA256 56d84ef689e2c42b43d6703c75bf1e1ecfe9cc0c2a63d263f318beb0d7539e68, 31713 bytes
- C9b_raw_313_cal.json, SHA256 a1313101eeb7a91af7e6219acb5877549cfebc481fa979849879c2f031a03d40, 23785 bytes

Entrypoint evaluate JS Function body. Tests replace final return runC9(); with test note. Raw replay auditor replacement:
```javascript
let a=[];for(let seed of QSEEDS){let f=fixture(seed);let stages={};for(let stage of ["train","cal"]){stages[stage]=makePaths(f,seed,stage).map(e=>{assert(validateEpisode(e),"actual source");return {sourceID:e.path.request.sourceID,ctx:e.path.request.ctx,startId:e.path.request.startId,start:e.path.request.start,events:e.path.events.map(r=>[r.u,r.v,r.before,r.after,r.signal]),endpoint:e.path.endpoint}})}let m=learn(f.registry,makePaths(f,seed,"train"),makePaths(f,seed,"cal"));let examples=[];for(let [i,ops,opts]of [[0,["a","b"],{}],[1,["b","a"],{}],[2,["a"],{blends:["b"]}],[3,["id"],{blends:["id-alt"]}],[4,["a"],{outOfSupport:true}],[5,["a"],{}],[6,["b"],{signalOps:["a"]}]]){let e=actualPair(f,"x",8,ops,seed+(i>4?500:i),"raw-test|"+i,opts);examples.push({path:e.path,predicted:m.predict(e.path.request,"algebra")})}a.push({seed,stages,examples})}return a;
```
No native source modification.
