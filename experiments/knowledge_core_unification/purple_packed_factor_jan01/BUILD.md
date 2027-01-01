# Explicit local experimental packed geometry solver
From repository root, build temporary libraries for exact native Gram, packed triangular candidate, and W32 native cold control. No checked-in binary, auto-install, or organism runtime change.

```sh
D=experiments/knowledge_core_unification/purple_packed_factor_jan01
G=experiments/knowledge_core_unification/purple_native_gram_jan01
K=experiments/knowledge_core_unification/purple_krylov_residual_jan01
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$D/triangular.c" -o /tmp/purple-packed-triangular.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$G/gram.c" -o /tmp/purple-native-gram.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$K/normal.c" -o /tmp/purple-krylov-normal.so
export PURPLE_PACKED_LIB=/tmp/purple-packed-triangular.so
export PURPLE_GRAM_LIB=/tmp/purple-native-gram.so
export PURPLE_KRYLOV_LIB=/tmp/purple-krylov-normal.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.purple_packed_factor_jan01.test_packed
python -m experiments.knowledge_core_unification.purple_packed_factor_jan01.benchmark 26341 48 repeated 24
python -m experiments.knowledge_core_unification.purple_packed_factor_jan01.capacity 26351 48 repeated 24
```

Only trusted local explicitly compiled libraries; optional packed solver failure invokes explicit original FP64 exact solver. FP32 lower words are geometry candidates, not source/M content, and source facts remain exact lattice/forward/rank/current-source qualified. Both precisions use identical native triangular controls, no default activation.
