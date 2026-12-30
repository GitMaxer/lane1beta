# HDC186 — hierarchical compact projector storage, exact guarded scores

32/32 complete 50,257 FP32 score vectors bit exact (including signed zero) for actual initial native source and 8 selected recorded HDC100 features per each synthetic shared/private column configuration. Union shadow correctly gives private absolute column precedence including values equal to initial base. Stale generation/content, foreign owner, missing current scope refuse. One component test passes.

| Shared/private absolute columns | Union columns | Raw packed vs dense clone+score median paired | Fully repeated digest-check score vs dense clone+score |
|---|---:|---:|---:|
|64/16|71|10.18×|0.94×|
|256/81|296|3.95×|0.67×|
|1024/256|1151|2.50×|0.55×|
|2048/1024|2559|1.08×|0.22×|

Compact base 51,463,168 bytes. Shared 256 columns 530,432 bytes, private 81 columns 167,832 bytes. Exact score kernel benefit disappears under repeated full SHA checks; no hot path claim on protected version. HDC188 tests prepared immutable bytes with current external guard. Synthetic overlays, real archived features only; no native authority. No hardware/RSS/energy inference.
