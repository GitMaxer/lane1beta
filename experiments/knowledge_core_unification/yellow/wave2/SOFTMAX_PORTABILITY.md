# Wave3 CE SHA portability: controlled CPU dispatch reconstruction
Shared Wave3 25a4afe incorporates Y08/Y09/Y11 exact files and notes first dose strict reconstructed CE SHA mismatch in its differing numeric environment. Do not relax original strict audit. We reproduced the mechanism of numerical mismatch on exactly the archived dose2963 raw SHA fb44e203fbd7685c7524a097d3921bc5fe388a6941b9a7c19d2cfae6eb83a6eb. Actual 139 scored native teacher receipt error SHA inventory, all original 50,257 FP32 logits per event rehashed. Same Python process configuration, Torch2.16.0+cpu, NumPy2.6.0, single thread; only PyTorch CPU capability dispatch changed in independently launched child processes.

| dispatch | exact reconstructed actual CE SHA | max absolute error vs AVX512 | number changed FP32 values |
|---|---:|---:|---:|
| native AVX512 |139/139|0|0|
| AVX2 |22/139|3.2782555e-7|5,765,295 / 6,985,723|
| DEFAULT |0/139|3.2782555e-7|5,845,063 / 6,985,723|

Same exact raw score bytes yield changed softmax FP32 last bits due only to dispatch. Concrete mechanism for portability mismatch, not proof of the peer's specific CPU dispatch setting. Local strict archived A72 audits remain true for their actual AVX512 environment; remote peer nonmatching SHA stays unqualified, no error threshold substituted. Retain exact original raw SHA and discrete receipt verification; for future cross-hardware qualified writer arithmetic archive actual CE tensor bytes in addition to digest, treat independently reconstructed numeric tolerance as diagnostic only. Never force unsupported CPU ISA. Reproduce in supported environment with softmax_portability.py and the exact unpacked raw archive. No native changes.
