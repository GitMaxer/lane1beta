# Explicit detached local native Walsh candidate
From repository root, build temporary libraries. Never check in binary or install automatically. No default/runtime changes. C99 no architecture-specific instructions.
```sh
D=experiments/knowledge_core_unification/purple_stream_walsh_jan01
G=experiments/knowledge_core_unification/purple_native_gram_jan01
P=experiments/knowledge_core_unification/purple_packed_factor_jan01
K=experiments/knowledge_core_unification/purple_krylov_residual_jan01
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$D/walsh.c" -o /tmp/purple-stream-walsh.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$G/gram.c" -o /tmp/purple-native-gram.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$P/triangular.c" -o /tmp/purple-packed-triangular.so
cc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared "$K/normal.c" -o /tmp/purple-krylov-normal.so
export PURPLE_STREAM_WALSH_LIB=/tmp/purple-stream-walsh.so
export PURPLE_GRAM_LIB=/tmp/purple-native-gram.so
export PURPLE_PACKED_LIB=/tmp/purple-packed-triangular.so
export PURPLE_KRYLOV_LIB=/tmp/purple-krylov-normal.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.purple_stream_walsh_jan01.test_stream
python -m experiments.knowledge_core_unification.purple_stream_walsh_jan01.differential
python -m experiments.knowledge_core_unification.purple_stream_walsh_jan01.benchmark 26541 48 repeated 24
python -m experiments.knowledge_core_unification.purple_stream_walsh_jan01.benchmark 26543 96 correlated 48
python -m experiments.knowledge_core_unification.purple_stream_walsh_jan01.benchmark 26547 128 unstructured 64
```
Library trusted explicit path, ABI bounded, no auto-download. Debian cc14.2.0 compile 422.8ms, child peak20,848KiB; binary15,384B SHA5aa18fac17ef201841e5f1007f51d4828e7f2f9166f755cdfaf5701370c4b747; C source SHA587c927b05b5e7c78a23b1cbd4298e5f7c48e46c480289e8dcaf9f9622687a06. First load0.304ms in independent differential. No binary committed.
