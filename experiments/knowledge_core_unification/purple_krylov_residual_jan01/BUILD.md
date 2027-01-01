# Explicit experimental native kernel reproduction (not runtime installation)
From repository root, build a temporary local shared library, then explicitly opt in:

```sh
D=experiments/knowledge_core_unification/purple_krylov_residual_jan01
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$D/normal.c" -o /tmp/purple-krylov-normal.so
export PURPLE_KRYLOV_LIB=/tmp/purple-krylov-normal.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.purple_krylov_residual_jan01.test_krylov
python -m experiments.knowledge_core_unification.purple_krylov_residual_jan01.benchmark 25841 48 repeated 24
```

No native library is built or loaded by an ordinary organism read; `Reader(..., kernel='native')` and a trusted local explicitly compiled path are required. The default experimental candidate remains NumPy. Missing/failed native candidate or iteration limit invokes explicit exact full selected numeric fallback if enabled and combined workspace fits, otherwise refusal. No source raw numeric substitution. The dynamic library is not a portable checked-in artifact; compiler/platform variation is measured, not assumed bitwise identical. The integer forward certificate and source proof are independent of floating implementation. Do not point the explicit environment variable at an untrusted library.
