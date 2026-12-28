# V140 — exact current-main resource archive qualification
Detached exact public main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f, untracked research-only staging with native main public-BPE constructor and actual acquisition, no tracked native runtime source differences. One fresh owner; 4/4 independently executed teacher features exact, 4/4 strict complete free rows exact, archived six native resource matrices after each actual distribution, owner rollback. 88 actual teacher acquisition ticks (incl exploratory first path),64 free ticks;120 resource snapshots total6,553,600→112,600B (58.20×), zero exceptions/fallback. One focused main unit test passed; archive implementation pre-modal V141. Reproduce from research branch using separate fresh worktree:
```
git worktree add --detach /tmp/lane-main-v140 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f
python -m tools.probes.main_requalification.stage_resource_archive /tmp/lane-main-v140
cd /tmp/lane-main-v140
python -m pytest -q tests/test_main_resource_column_archive.py
python -m tools.probes.deep_research.resource_archive_main_panel_v140 --assets /tmp/lane-public-gpt2 --output-dir /tmp/v140
git diff --exit-code HEAD -- ziwago
```
Archive tensors only, no main merge or default deployment.
