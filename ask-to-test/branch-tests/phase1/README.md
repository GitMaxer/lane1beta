# Phase1 / 1b independent reproduction

Exact PR #19 branch tip `5d10c5f3dfaa3058a1e357cbc9a199b110fb6f91` (`improve/phase1-credit-geometry-perf`), CPU PyTorch 2.14.1+cpu, 2 threads. `python -m pytest -q tests/test_phase1_lane1beta_improvements.py tests/test_phase1_tick_atomicity.py tests/test_phase1b_d2h_and_wave45.py --disable-warnings`: **21 passed in 2.17 s**. Tests of opt-in mechanisms and atomicity are not integrated-main validation or proof of end-to-end benefit. See `pytest.log`.

## Native 16×1024 stock-path comparison

Repeated the current-main probe using the actual candidate checkout, same public BPE assets, seed 71, 44 genuine candidate token IDs and default-off settings. Real constructor, automatic routing, 16 windows ×4 ticks. 16/16 finite eventful windows, median 38.60 ms/physical tick (main local CPU 37.05), peak RSS 2217.8 MiB (main 2229.6). No meaningful throughput improvement established on this short untrained stock-path sample. See `stock-comparison.json` for matched event, selected token ID and per-frame summary counts, and `native-16x1024.jsonl` for each observed frame. This tests stock-default behavior only and does not prove complete state/tensor parity or opt-in speedup.
