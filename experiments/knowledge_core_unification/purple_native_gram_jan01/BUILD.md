# Explicit local experimental native integer Gram build
From repository root, build a temporary C99 library, explicitly opt in to it and (for the prior native cold read control) W32's separate library. No checked-in binary, auto-download, or ordinary organism runtime change.

```sh
D=experiments/knowledge_core_unification/purple_native_gram_jan01
K=experiments/knowledge_core_unification/purple_krylov_residual_jan01
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$D/gram.c" -o /tmp/purple-native-gram.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$K/normal.c" -o /tmp/purple-krylov-normal.so
export PURPLE_GRAM_LIB=/tmp/purple-native-gram.so
export PURPLE_KRYLOV_LIB=/tmp/purple-krylov-normal.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.purple_native_gram_jan01.test_native
python -m experiments.knowledge_core_unification.purple_native_gram_jan01.benchmark 26241 48 repeated 24
```

Only trusted local explicitly compiled libraries; no default kernel activation. `Reader(...,strict_audit=True)` independently recomputes the full exact Python Gram before every native factor, refusing mismatch and using explicit Python exact fallback. Main detached speed panel also independently verifies each actually qualified native factor's exact Gram digest/rank after timing, and existing Python integer forward/source proof always remains mandatory. This is not a production installation.
