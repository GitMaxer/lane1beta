# Preflight blocker

The prescribed `--preflight-only` invocation failed in the isolated `-I` child before the provided test suite or resource-cap measurement:

```text
bootstrap_entry.py -> run_speech013.py -> import numpy as np
ModuleNotFoundError: No module named 'numpy'
```

The SPEECH-013R instructions explicitly say to stop when isolated mode cannot resolve installed site-packages. No environment bypass, package installation, runner edit, normal-mode import, or model launch was attempted. The preflight-only failure did not create a launch ledger or model-job directory, so the one model slot remains unused. This evidence records the blocked state; it is not a scientific result.
