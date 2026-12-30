# Ask to Test #22 — independent G11 v2 fresh seed 4031

Maintainer request comment 8209086997, independent reproduction of Wave8 shared G11 v2 positive seed4013. Exact donor source commit 1dbfa15165d857758ebcba0caa091a28d31d968e. Donor 4013 report was read to understand frozen protocol and limits; no output data used to choose/fix treatment, thresholds, or source cohort. This independent request is separate from previous Ask Wave5 verification.

## Prospective seed and frozen code

Fresh **4031**, selected before any whole-owner run. Local filename, shared donor Git tree name and all known Git commit-title searches showed no prior seed4031 run/inventory. Donor's original seed allowlist is (4013,4019,4027); owner branch may run 4019/4027, so Ask uses distinct 4031. The earlier prospective import-only check for 4019 was never launched as an owner and is retained for transparency; no observed native outcome or parameter fitting. No seed replacement if 4031 fails.

Exact donor files copied from git objects into this separate Ask prep; blob and SHA both verified:
- run_g11.py: blob eafc747c2d235fe13cdba0b0a837b361c582d190, SHA256 29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde
- audit_g11.py: blob 734c3572259b635c75dc300487f117aeef571183, SHA256 7c8e8287d651a2020673e274a89dd148a5bd71e6923de280208a967336964a2a
- test_g11.py: blob e2168046414609b21a3c2f741cc38545fc3a24e9, SHA256 ac08c74af9df433ed8e40ee4f914b47e2f796abd36931e0ada4514d14bc3a4d0
- PREREG.md (original donor text): blob 4b861d37ab206919c7356740de4b2ed365c066ba, SHA256 2fc2cb3b472e11f4226aa53048972514ffc90a04e2cf3084447dbf96dc426ec5

Imported Wave8 helper sources satisfy donor PINS; independent-preflight-4031.json records exact sources and runtime SHA. Additional Git blob identity checks at the same shared commit match local imports byte-for-byte:
- blue_hmce_relation_gate/relation_gate.py a05634e504966f3ce4b1dcd056fb4d5657653122
- blue_hmce_address_provenance/address_provenance.py fbdc8a08fd843de4e1186e39fba9ffdb9a06f806
- blue_hmce_pole_provenance/provenance.py f9cf386f2c19dc7ec7078c5fcab043d7e1612dc6
- blue_hmce_native/run_native.py c9e6b07fbbb81ab689c04a87a6f947cd820e4dfc
- blue_hmce_native/source_panel.py 64953bfa159a20306aafe3c246f5f43247f52d31

**Sole protocol adaptation:** isolated process seed allowlist replacement in run_fresh.py to permit 4031, then call exact unchanged donor run. The donor file/algorithm/thresholds/source design/training schedule/observer/physical ticks/pristine-owner restore/stock parity/dose/tolerance/caps are unchanged. Wrapper writer preserves exact donor JSONL serialization and 768 MiB cap. No Blue/shared/main mutation. Exact native runtime digest 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71, same e6 runtime and training trees as current shared.

## Source and treatment

Original lexical A inventory held fixed, **visible** color attribute tan, red, blue, pink, two training templates plus one held literal form per color. 12 native source rows; 8 evaluated per arm (variant0 train, variant2 held), variant1 additional native teacher exposures; three balanced 24-lesson training waves, 720 physical ticks per arm. See exact ordered schedule, raw SHA, literal spans, actual public BPE IDs and independently decoded UTF-8 witness in independent-preflight-4031.json (exact tokenizer functions on assets, no owner allocated). Hidden target knowledge, autonomously learned grammar, and novel identity transfer are not tested here.

Four arms exactly stock, key_only, source_cue, common_cue_sham. Candidate source-key+source tangent versus source-key+common-role tangent uses same .35 rad norm-preserving transport; candidate and sham must pass actual cumulative W-path relative difference ≤5%. G7 evidence joins selected source row to actual CA3 answer-independent query, actual apical context and actual stored row pos0 cue. No external decoder/logit or teacher answer in routing. Unknown/empty source eligibility will not borrow global foreign rows. Frozen whole-owner inventory includes only known visible source colors and held templates; unsupported raw/unknown eligibility and missing source-witness no-global fallback independently tested in small actual native component method tests (6/6 PASS). We do not add an extra unknown whole-owner rollout, which would change the protocol, nor claim tested unknown identity natural language behavior.

## Gates and audit

Full same-pristine-owner, exact W/clock and stock bare/wrapped parity on two cases, exact teacher/writer ticks/CA3 trace/actually applied W path, true actual free first decisions and learned EOS, full GPT-2 50,257 FP32 score receipts, physical data. Both train and held red/tan must be correct after candidate vs controls, prior eventful/wrong held → newly correct, no deterioration of other previously correct colors, and actual selected row and cue, read, full scores, physical distinction. Compare all arms even negative. Donor audit_g11.py kept exact; independent streamed audit additionally verifies raw BPE literal witness and observed typed source key in each write, actual source no-global fallback/refusal, separately counts eventless vs eventful first errors, first-correct but EOS-incomplete, held results and learned EOS. Any strict parity/provenance/dose/receipt error remains a qualified failure; preserve all raw and stack traces. No new threshold, no retry to conceal, no main/default change. 4013 positive was visible property only; one new independent seed does not prove generality.

## Execution

    ./launch.sh --verify-only
    ./launch.sh --tests
    ./launch.sh --preflight --out independent-preflight-4031-new.json
    # only after explicit reserved owner slot and same donor resource floor
    ./launch.sh --seed 4031 --out raw-4031.jsonl > raw-4031.log 2>&1
    ./launch.sh --audit raw-4031.jsonl > donor-audit-4031.json
    ./launch.sh --independent-audit raw-4031.jsonl --out independent-audit-4031.json

Actual native owner start requires MemAvailable ≥5,033,165 KiB, active floor 1,572,864 KiB, wall cap 3600s, RSS cap 2,936,012 KiB, one worker/thread; **do not lower resource guard** or bypass quota. Wait for authorization and available memory. Import-only runtime/source/BPE and isolated component tests allocate no Flat owner. Default launch environment sibling read-only Blue/shared checkouts, exact CPU public assets, no paid resources. Override BLUE_CHECKOUT, RUNTIME_CHECKOUT, LANE1_PYTHON, LANE1_ASSETS with exact matching files only. Reconstruct raw from eventual lossless split receipt parts and verify SHA.
