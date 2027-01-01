# Explicit local experimental C99 build (no runtime installation)
From repository root, build both W32 reference kernel and W33 fused control library. No checked-in binary, auto-download, or ordinary organism runtime change.

```sh
K=experiments/knowledge_core_unification/purple_krylov_residual_jan01
D=experiments/knowledge_core_unification/purple_mixed_krylov_jan01
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$K/normal.c" -o /tmp/purple-krylov-normal.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$K/normal.c" "$D/normal32.c" "$D/stage.c" -o /tmp/purple-krylov-mixed-fused.so
export PURPLE_KRYLOV_LIB=/tmp/purple-krylov-normal.so
export PURPLE_FUSED_LIB=/tmp/purple-krylov-mixed-fused.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.purple_mixed_krylov_jan01.test_mixed
python -m experiments.knowledge_core_unification.purple_mixed_krylov_jan01.benchmark 25941 48 repeated 24
```

The initial negative Python-loop mixed candidate in `mixed.py` is retained as a research contrast. To reproduce it explicitly, compile `normal32.c` alone and set `PURPLE_MIXED_LIB` to that trusted local library. Final reader uses fused library exclusively when explicitly selected. Never select an untrusted library; exact lattice proof and source authority remain Python invariants.
