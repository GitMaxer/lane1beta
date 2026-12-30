# HDC188 — immutable prepared compact-layer snapshot

Final 96/96 actual feature × synthetic layer complete 50,257 FP32 scores exact vs full dense materialization. Final implementation uses opaque registered handles, immutable byte snapshots and no exposed mutable tensor; a forged handle refuses. Ordinary mutable input changes after capture cannot change output. Source owner/key/digest/shared generation receipt before and after score, mid-read revocation refused. Torch internal buffer views are scoped read-only-by-contract, not hostile native-code tamper resistance; callbacks never receive views. One test passes (and HDC191 shared-base extension separately tests multiple source handles).

| Shared/private absolute columns | Prepared logical bytes | One-time prepare s | Median hot vs dense clone+score | Median hot vs repeated digest HDC186 |
|---|---:|---:|---:|---:|
|64/16|51,610,280|1.015|7.00×|9.72×|
|256/81|52,076,480|.431|4.20×|6.20×|
|1024/256|53,848,040|.811|1.92×|3.97×|
|2048/1024|56,765,416|1.749|1.17×|3.11×|

Times measured one-thread Torch CPU with concurrent native experiments, paired within same benchmark; not full-runtime, RSS or energy. Preparation excluded from hot timing. Base initially allocated per prepared source; HDC191 shares immutable base by byte identity, actual recovered trained W shadow separately. Current source receipt is detached simulated owner proof, not a substitute for real native SourceScope.
