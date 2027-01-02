# Stage48 — evidence-qualified salience allocation repair during GPU-native learning
Recreate exact Stage47 initialized owner move and successful first native
GPU wave (120 ticks). Before wave2 record actual devices and CPU hashes of
dense, sparse, salience and usage. Only if salience CPU and dense CUDA,
consistent with actual Stage47 line41 failure, move existing salience to
dense device (assert exact hashes) and patch two new-row allocation calls
in disposable ReadoutBanks._imprint_ca3_pole to use actual query.device.
No target or learned values changed. Continue original wave2/3 schedule
under same actual owner. If another error, first full traceback and partial
clock, no silent fallback. Four fixed actual native free queries only if
three waves complete. Source static line mapping and actual device
receipt both necessary. One official FREE T4 only, no existing runtime,
420s guarded child; async polling/own cleanup. Not a production patch.
