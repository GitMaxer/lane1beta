# C10 — learned temporal role binding with independently measured entities

Detached synthetic hosted JS, not native or free language. No fixed provided entity coordinate: each synthetic latent identity generates independent noisy 24-dimensional sensory observations; learner builds prototypes from eight separately observed identity-grounding receipts for each of 12 stable identities. Eight identities participate in relation training; four additional identities are sensory-grounded independently but have no role-event training. Genuine unregistered identities and hidden sensory aliases are separate tests. Physical event producer emits two observed temporal slots (ticks1/2), noisy raw relation and role-query cue vectors, and independently observed consequence identity or null at tick3. Inference sees only request, not target or symbolic role/relation. Four relation-cue clusters and two role-query clusters learned unsupervised from actual training signals; forward and reverse physical consequences differ despite same temporal order; negated and symmetric relations actually have no directed role witness. Source ownership exact object identity in trusted local synthetic adapter, not external authentication.

Signed role binding learns shared scalar coefficients A,B on (x1+x2)/2 and (x1−x2)/2 to match actual observed target prototype, separately by observed cue-cluster pair. The sign of B learns which slot is relevant (not supplied). Comparison: learned discrete slot pointer from actual target correlation, unbound sum, strong learned dense sum, full role-specific ridge from concatenated observations, and factorized dense shared denoiser trained on identical independent grounding data plus learned signed gate. All share grounding confidence, cue candidate and closed/ambiguous refusal gate. Calibration records are distinct actual pairs and source IDs, audit only; no heldout retuning or calibration-based model selection. No superiority over pointer or factorized dense claimed.

Initial seeds317/331/337, C10b independent347/349/353. Per seed96 grounding sources,128 event train sources,128 separate calibration sources, heldout raw render template. Unseen known-entity ordered pairs exclude event training and calibration pair keys. Unseen grounded-entity panel contains identities with sensory evidence but no relation-role training; not completely unobserved identities.

## C10b actual results
- Signed, learned slot-pointer, and factorized dense tied:288/288 unseen ordered pairs;912/912 unseen grounded-identity role combinations. Unconstrained dense role288/288 known pairs,390/912 unseen grounded identities (144 wrong,378 refusal). Unbound sum14/288 known,37/912 unseen; dense sum55/288 and51/912 with many wrong guesses. Independent calibration all128/128 for signed, pointer, dense-role in all three seeds (includes64 explicitly closed witness rows per seed).
- True exact measured-vector role swap and role-query swap: independently issued measurement source handles reused in reverse temporal order, no resampling; same raw measured cue where required. Signed/pointer/dense-factorized300/300 exact each, sum0/300, dense-role73/300 and72/300. This isolates order information rather than independent observation noise. Other independently measured swap panels also exact for shared binding.
- Negated72/72 and symmetric72/72 correctly returned no directed identity; ambiguous positive/negation72/72, ambiguous role cue72/72, missing role72/72, out-of-support relation72/72, and genuinely unregistered identity72/72 refused by signed. Strong noise .24: signed12/72 correct,60/72 refuse, no wrong; full dense role5 correct,2 wrong,65 refuse.
- Grounded identity collision (two actual stable identities same raw sensory center but separate independent grounding observations): all18/18 refused. **Hidden ungrounded alias** same actual sensory law as a known identity yields72/72 unsupported wrong outputs across signed, pointer, dense-factorized. **Hidden role alias** same exact noisy role signal + actual measured entity vectors but different true consequence witness yields300/300 wrong in shared binding. Grounded evidence and role order cannot establish unknown alias absence. No claim identity of semantic concept, arbitrary relational generalization, or free-text ability.

19/19 checks; C10b full result exact repeat. Actual hosted V8 ~6.3s for C10b, no native/OS RSS claim. Entrypoint evaluate JS Function body; tests replace terminal return run();. All source and aggregate results saved, including exact measured paired samples. C10b result split per seed into main and exact_pairs arrays to preserve original content; reconstruct each object beginning seed, exactSwap array, then remaining main fields in saved order. Raw deterministic independent replay all actual ground/train/cal source receipts (not original complete per-test raw trajectory), note schema ground=[sourceID,UID,vector], event=[sourceID,rawRelationSignal,rawRoleSignal,[[tick,vector]...],witnessTick,witnessTarget]. No symbolic operator labels in receipt. Exact measured pairing samples in evidence_exact_pairs. 
## Artifacts
- C10_initial_reference.js, SHA256 5388ad9becb30079c1f5641d46207ba2741b2fc3cd59b4a027e316a8e8d01fcd, 12052 bytes
- C10b_reference.js, SHA256 068f757c0b0cd806015031fa4bafac42bcc773d9a2cf9ec84fbbc46defb231f8, 14666 bytes
- C10b_tests.js, SHA256 1326bb2e0f869e8c1f968af3d2ee60f860736377e8a9e4edc97dd5efb6f57061, 2889 bytes
- C10_initial_evidence_317.json, SHA256 bb38fefed4e32173ed9ee3d25b5568d734a612524b660d0a8d9e0bd4c7e733e2, 23442 bytes
- C10_initial_evidence_331.json, SHA256 c892226655ce952be7bdb76890a545131148fdfb788277aee1b2ab16ac91f314, 23445 bytes
- C10_initial_evidence_337.json, SHA256 7f9bc37714a3bfc695b094c5113ef43a402c0f75d2910fe399b0cc9a0fced176, 23488 bytes
- C10b_evidence_347_main.json, SHA256 766381fd88a20b0cd769f9e0328d39c1bfb4701df39721d4fe727cafb9fa0f37, 25757 bytes
- C10b_evidence_347_exact_pairs.json, SHA256 15845a97e3e299134831d2c6b0265f554aa50eadb743e7d155b269962fccffeb, 24335 bytes
- C10b_evidence_349_main.json, SHA256 9f9ee063e613941f2d7e78335413960a4a41d061e27945ca19e0059955317c4a, 25746 bytes
- C10b_evidence_349_exact_pairs.json, SHA256 da2f4168822656a8d6b91c81feacb7798a7e5e4b549680de46d11552bdc45527, 24335 bytes
- C10b_evidence_353_main.json, SHA256 0912e7789e46c936146874d057ec4a5428622c5b0bde02cb665048080da4596b, 25798 bytes
- C10b_evidence_353_exact_pairs.json, SHA256 b4dc70b42cdf33b739b2c6fa09eeed43478baf307872e4afc2089e75c0f2158a, 24305 bytes
## Raw source replay (all30 chunks)
- C10b_raw_347_ground_0.json, SHA256 843ad617ba8e7dbca50298c11cdff5b686342b1a7a7dd29541eb85d263250d12, 32756 bytes
- C10b_raw_347_ground_64.json, SHA256 3fe1611557b634c7e1194baef600d0763ae8f0b526c0890fbc8d990d99b34ee7, 16435 bytes
- C10b_raw_347_train_0.json, SHA256 b8f549c1cbd455e7a49f052a9939434bd494c1442ca96aad1ff3a2884fbfca80, 40367 bytes
- C10b_raw_347_train_32.json, SHA256 749071f05aa97459fe4ee731eddd43b00c79fc21e3b0fa8ebdaadc25b35d1a8b, 40197 bytes
- C10b_raw_347_train_64.json, SHA256 478feed2a5ed94d483b2042bf13d290663f818e5fbe54d1a82ea9d88eee3f5f8, 40306 bytes
- C10b_raw_347_train_96.json, SHA256 ef63784da8ffa6e5f56a9fccc7fc4cfd9db4cc0ba1048b4f3517ff939047dcae, 40405 bytes
- C10b_raw_347_cal_0.json, SHA256 655c6844f716b3bec04740175da077920fce865ea100c786a49da0c031cc3f32, 40304 bytes
- C10b_raw_347_cal_32.json, SHA256 77c657a3e3368ea02622c82c94b4bfe2cec74c187c49f378c60f714c2b2ad86d, 40195 bytes
- C10b_raw_347_cal_64.json, SHA256 aa95db4c175bbed0e6f4244cff3ebe9dfd8246f1be23f1347fa887da90e25ec7, 40310 bytes
- C10b_raw_347_cal_96.json, SHA256 0c665c40db6e67dc1b9bfdf6a709d91643562d97d35414df95dda8f14efbb987, 40301 bytes
- C10b_raw_349_ground_0.json, SHA256 ac77619fce3f4a903b39beaaabe6faf7d63a5db683464822c5a7f480e7f0ce82, 32695 bytes
- C10b_raw_349_ground_64.json, SHA256 94cc88bed33896e14cc789ac8a00bcb1ba92b20232a0889c7325c3662a047f9b, 16431 bytes
- C10b_raw_349_train_0.json, SHA256 5df1c0334897c870214b9b139ce0a55868c71b2efa6336dd5f2aba048263f0bb, 40308 bytes
- C10b_raw_349_train_32.json, SHA256 5477efe5e97911c6fcfc8ddb3234ba488a5b7cbd410658abad092cc9951f73be, 40160 bytes
- C10b_raw_349_train_64.json, SHA256 248fa82136df0f2d526216cf9d7e5472911e06bdb23f9f5fbcc7dd8c46c09b1e, 40240 bytes
- C10b_raw_349_train_96.json, SHA256 6e353e5c29b97c0e3bc66707696762f8cf40b13c949da396b9f0414138207a40, 40233 bytes
- C10b_raw_349_cal_0.json, SHA256 5267957d93b18185b616a6dac1a67975187d5c10ca1d199aaedba387d0353612, 40161 bytes
- C10b_raw_349_cal_32.json, SHA256 25d90802cb017bcf498e907d9dc6651e1610b2b3f28f3b5bcb73983ea8e102a1, 40135 bytes
- C10b_raw_349_cal_64.json, SHA256 2acdbbdff3e601be7fc7a01b270ef8e605310f06daa6c4474021303c81594851, 40136 bytes
- C10b_raw_349_cal_96.json, SHA256 0d98340ff8d9f942059509c6fa1dc8c8c1b8c42f957e6966db31cfdcf5992076, 40247 bytes
- C10b_raw_353_ground_0.json, SHA256 f3cba57e38d5abb65f8a50cc142f86f3886e70da6452b1d61c5ce4b1d3c5db6e, 32758 bytes
- C10b_raw_353_ground_64.json, SHA256 19a37e241373c293a4553196ce05d838967c523da2ba43eb3dd47b183e0bf32e, 16474 bytes
- C10b_raw_353_train_0.json, SHA256 f407b7f346897aef4389111a237393468aed0bfd88a1b7d6d85ef56d993636f8, 40297 bytes
- C10b_raw_353_train_32.json, SHA256 0091e7f539838dadf36a46824cbf1f60ef24a6a27655d0fe65473c4a4f51f6a7, 40347 bytes
- C10b_raw_353_train_64.json, SHA256 826d8adcdcee536f018f6ad58256eb52d2ec4ce17c38f61715da45afe141848c, 40392 bytes
- C10b_raw_353_train_96.json, SHA256 6fbef65e2e118e282a7e48b317632d70a38f488be1b267a39619f976f2a2cfcb, 40341 bytes
- C10b_raw_353_cal_0.json, SHA256 d34519fb835641d8f036499c3206fec6d97e711cfb8ed19529ae524e2ed2af28, 40278 bytes
- C10b_raw_353_cal_32.json, SHA256 6e970270c163a971d8fcd984d16361d93472ac22e4ed333f6a1fc9c39165720a, 40277 bytes
- C10b_raw_353_cal_64.json, SHA256 7db03b019421c0a99da175c6b80150a57e9618bd7eb5d63ee6d064b9257488f9, 40314 bytes
- C10b_raw_353_cal_96.json, SHA256 335fc0b8332f8524d110e1a0c43360f066c963d32fa3d5b5028e083c0c2c3b2b, 40263 bytes
Raw replay auditor replacement:
```javascript
let a=[];for(let seed of SEEDS){let w=sourceWorld(seed),t=training(w,seed);a.push({seed,ground:t.ground.map(x=>[x.record.sourceID,x.record.uid,x.record.vector]),train:t.train.map(x=>{let r=x.record;return [r.request.sourceID,r.request.relationSignal,r.request.roleSignal,r.request.observations.map(o=>[o.tick,o.vector]),r.witness.tick,r.witness.target]}),cal:t.cal.map(x=>{let r=x.record;return [r.request.sourceID,r.request.relationSignal,r.request.roleSignal,r.request.observations.map(o=>[o.tick,o.vector]),r.witness.tick,r.witness.target]})})}return a;
```
No native source modification.
