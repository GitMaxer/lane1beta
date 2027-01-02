# GOA Lab — portable offline handoff
Scope: delegated SYNARCH B01–B05, C01/C04–C06, D01–D09. Root-owned A and C02/C03 are not included in this regression count. This is a detached research library, **not production HKB, native organism, GPU or language-generation qualification**.

## Requirements
- Python 3.10+ (actual clean local runner: Linux Python 3.12.16, NumPy 2.3.5).
- NumPy is the only non-stdlib requirement for these tests; other versions/platforms not independently qualified.
- Keep this directory hierarchy intact: D05 uses local C01 and D01/D02; D04 uses D02; D07 reads operator manifest; D09 reuses D08.
- Local pinned actual sources already present: joint_c01/pinned (Orange G32, Yellow GY12, Ultimate), operator_lab/gy31_pinned, resilience_d06/gy37_pinned. All use exact local Git/source manifest checks; no fetch/install/credentials in runner. Do not copy credentials or Kaggle tokens into the lab.

## Quick regression
From any working directory:
    python /path/to/goa-lab-20270102/lab_runner.py
From lab root:
    python lab_runner.py --examples --receipt local_test_receipt.json
    python lab_runner.py --verify-only
    python lab_runner.py --group B
    python lab_runner.py --group C --group D
    python lab_runner.py --group D01-D03
    python lab_runner.py --group D08 --group D09
    python lab_runner.py --skip-pinned

Default runs isolated local unittest suites, verifies each live checksum manifest first, uses fixed hash seed/thread caps, and prohibits Python socket network operations in child test processes. It forwards only runtime path/temp metadata, no credentials. It does not retrieve sources, install dependencies, rerun long campaigns, submit Kaggle, publish, mutate HKB or overwrite prior benchmark data. The audit guard is not an OS security sandbox against hypothetical malicious code; inspect pinned source before execution. 
Optional local demos use --examples (non-writing D01 example and actual pinned adapter smoke). --receipt creates a new file only (refuses overwrite). --timeout controls per-suite timeout seconds. --skip-pinned skips suites that rely on actual upstream source snapshots (including grouped D01-D03); D07/D09 still require local sibling modules/manifest. No automatic fallback if a pin is missing.
 
## Verified run and accounting
D10_TEST_RECEIPT.json: **120/120 distinct unittest methods passed**, zero skipped/failures, 16 groups, 18 live manifests /163 checksum entries, 2 optional local demos passed. Total subprocess suite time ~10.74s on this CPU. Tests may internally run multiple fixture cases; those are not counted as separate unit tests. D01-D03 run as one group (11+4+10 =25, counted once), D05 reuses prior source pins (not an additional independent source set). 
All live manifests current; operator_lab/D01_PRE_D03_SHA256SUMS and D02_PRE_D03_SHA256SUMS intentionally archive earlier pre-audit bytes and must NOT be used as live manifests. D03 report records actual patch and preserved logical receipts. 
LAB_INVENTORY.json contains evidence/authority limits, report paths, test groups, source pins, final D08 metrics; operator_lab/operator_manifest.json contains 11 explicit semantic operators. make_lab_inventory.py regenerates handoff from the existing receipt, not from new experiments.
 
## Individual commands (local, no network)
Each directory has its own REPORT_RU.md and frozen receipts/checksums. Unit tests can be run directly from its folder, e.g.
    cd operator_lab
    python -m unittest -v test_goa_api test_factored_count_adapter test_d03_audit
    python example.py
    python pinned_adapter_demo.py
    cd ../multiway_d08
    python -m unittest -v test_multiway_lab
    cd ../episodic_d09
    python -m unittest -v test_episodic_lab

Benchmark reproduction instructions are in each report. **Do not run benchmark CLIs in place if preserving frozen receipts**: some scripts write result.json and measured wall timings change. To rerun larger campaigns, copy the complete necessary lab hierarchy to a new scratch directory, then run report-specific CLI there. Default runner intentionally avoids those campaigns. B/C/D smoke tests use small local fixture workloads only.
 
## Next development handoff
Qualified as detached contract/prototype:
1. Immutable current typed source + separately scoped context/request/version; exact lookup/fixed path and independently verified selected witnesses. Delegate recursive/full observed count to actual Yellow, current qualification and complete source scope mandatory.
2. Keep strict clique compatibility separate from restricted k-plex/quasi hypothesis. Unknown remains unknown; relaxed candidate can guide evidence acquisition, not certify truth.
3. Exact observed count, factor blocks, selected witnesses and full output are distinct budgets and statuses. D02 proves an exact count can survive an expansion refusal. D08 count kernels and multiway output are conditional optimizations, not qualified native replacements.
4. Geometry (including mixed curvature) optional candidate ranking/priority only; exact index preferred narrow known queries. Never use shortlist as complete proof.
5. Active acquisition can extend observed compatible groups; simple dynamic topology competitive. D05 demonstrates actual detached HKB author revision then reissued exact proof; production issuer/source/lease authentication still missing.
6. Source-label resilience and declared upstream dependency cut are separate diagnostics; incomplete lineage undefined, no actual deletion. Semantic intent parser guards ambiguity before spend.
 
HOLD:
- External learned exact implementation dispatcher D04, episodic D09 (cost exceeds available headroom).
- Automatic relaxed-group or depth/operator inference from limited observations (B01–B05/C05–C06).
- Inferring absent task objective solely from identical geometry (D07).
- Any automatic source promotion, truth from agreement, curved graph as factual authority, native default/writes or language gain claim.
 
Next meaningful milestone is actual production source/owner binding and causal native readout comparison, with independently qualified current source and evidence, no geometry shortcut, unchanged protected skills, full content and natural EOS. This lab has not executed such native qualification.
