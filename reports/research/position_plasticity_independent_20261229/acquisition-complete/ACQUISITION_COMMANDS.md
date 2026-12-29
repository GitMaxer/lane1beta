# Subsequent exposed acquisition-stage experiment: exact executable specification

Do not execute until all 24 registered primary pilot entries have completed or explicit failure receipts. This guard is in acquisition_run.py. Do not select only favorable arms. Initial separate exposed-seed diagnostics: seeds 301 and 302 (their prior acquisition mechanisms differ), native 12 fixed joint waves, all six mesh-vector encoder writer conditions. The stock acquisition arm must match the earlier same-seed raw base receipt exactly. Other arms share initial state and fixed corpus but change this one writer before role registration. W EOS protection and frequency controls remain identical; no role bank or factor cue at this stage. Report exact old free bytes+learned EOS across all histories, qualified only if 6/6; actual per-position eventlessness, wrong token, and premature EOS, plus actual mesh update budget and W training receipt. No arbitrary changes to thresholds or waves based on these exposed cases. No fresh holdout claim; 305–308 remain reserved.

From the restored workspace root:
    source independent_protocol/env.sh
    mkdir -p acquisition_raw
    for seed in 301 302; do
      for mode in stock content_only eos_only freeze count_matched norm_matched; do
        python -u independent_protocol/acquisition_run.py --assets /path/to/assets --dir acquisition_raw --pilot-raw raw --seed "$seed" --mode "$mode"
      done
    done

Count/norm matched arms require preceding complete stock and content training receipts. The diagnostic runner deliberately refuses launch while main pilot record is incomplete. If baseline-replay assertion or another invariant fails, retain raw failure and do not claim matched results. Additional timing-window diagnostic proposed in ACQUISITION_DIAGNOSTIC_PLAN.md is a separate follow-up; this script does not silently change free evaluation recovery.
