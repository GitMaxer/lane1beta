# Explicit detached W44/45 recorded projection and eligibility

A narrowly scoped CPU binary32 ingredient from W44/45, not a live compiled
Mesh or trainer modification. The current native integrate code is executed
on a private clone with only the raw zonal projection and optional
winner-gated zonal eligibility helpers replaced in its private globals.
Native metadata admission, NE, chemistry, recurrence, winners, both physical
trace updates, clock and telemetry remain unmodified. No physical tick skip,
new topology, default import, or externally supplied executable or callback.

The pinned source builds in a private directory on explicit audit invocation
only (Linux x86-64, GCC, strict binary32 SSE, nearest, FTZ/DAZ off, no
contraction). Unsupported signed zero/negative inputs, graph weights and FP
environment use the native path; cache validity is dropped before re-entry.
Independent raw-field comparisons include every projected column even when
native qualification masks it, and every zonal per-contact eligibility when
compiled. Every complete recorded frame and owner state are exact.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.probes.zano_research.audit_compiled_recorded_projection
# Optional genuine fresh public-BPE Flat inputs, no G3 checkpoint
python -m tools.probes.zano_research.audit_compiled_recorded_projection --assets PATH
python -m pytest -q tests/test_zano_compiled_recorded_projection.py
```

Local current Mesh source SHA a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8.
Pinned C source SHA 710680ad57b26e64598635c2a02d7a9036f6e35d274d3b77fa22d6e9f78dccf1.
The four focused tests cover duplicate contacts, subnormal, non-neutral
NE, signed-zero/negative fallback and re-entry, unsupported graph weights
and graph version drift. Compiler absent/unsupported FP is explicit skip
of compiled qualification, not evidence of parity.

## Measured detached endpoint results

Three rotating endpoint repeats with clone, index/preparation and every
physical native call included; exact comparison outside timed region;
cold private compilation separately measured (~0.13–0.16s in first run).
Synthetic changing-input geometry 4×256, 8×512,12×1024, 48 unique
physical ticks; actual public-BPE untrained Flat 4×256, seeds 71/83,
48 physical ticks across free generation and genuine sensory windows.
Every raw field, native frame and complete owner matched; all six actual
Flat strict anchors restored, all 48 compiled projection/eligibility
calls qualified. Actual Flat had 100 held rows/192, but **zero partial
changed rows qualified** by reverse-incidence threshold, so this is not
evidence of real-world sparse-column benefit.

| Panel | Native full | Torch dirty rows | C dense | C indexed | C dense + elig | C indexed + elig | Native projection + C elig |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic, second run | 49.535 ms | 44.913 | 37.277 | 42.371 | 38.700 | 35.934 | 33.977 |
| Actual Flat, second run | 27.126 ms | 26.660 | 25.541 | 27.046 | 24.835 | 24.403 | 25.937 |

First actual endpoint replicate Native 23.740 ms vs C indexed + eligibility
18.814 ms, while C indexed projection only 23.715 ms. Second replicate
shows smaller, mixed gains and no established strict whole-organism
speedup; the strongest synthetic ablation is native projection + C
eligibility. Cold build cost far exceeds this small stream saving.
Synthetic ordered indexed contact computations (not theoretical FLOPs)
were 21,108/100,272/299,240 vs dense 53,248/245,760/786,432 respectively,
with routing overhead measured too. No actual Flat partial row despite
dirty-row savings. Peak RSS combined second audit 543944 KiB.

**Gate:** optional detached diagnostic only. The C ingredient is exact
in the tested current CPU streams, but no live owner, thread/platform,
G3 GPU, long-run whole-organism, or native training speed qualification.
Changing the source or default runtime requires independent requalification;
no automatic compiler invocation or active C integration.
