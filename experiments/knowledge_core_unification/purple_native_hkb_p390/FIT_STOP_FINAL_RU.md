# P390 — полный независимый fit-only adaptive stopping cohort: 2/3 vs 0/3
Все шесть заранее зарегистрированных native CPU arms выполнены на exact detached HMT12+P262 fallback, same seed initial, fixed4 train prompts only, identical fit-only check schedule 8/12/16/20/24/28/32. Earliest two consecutive fit gates (all4 exact free + natural EOS, physical source event + teacher top1/EOS over full vocab) stop without OLD_HELD/A/B feedback; fixed32 control ignores same check. Terminal old6+A6 primary, B held independent confirmation and never used for selection. No outcome-based alteration, no runtime/default change.
 
| Fresh seed | Policy | Stop wave | Old/A/B correct natural free | Strict gate | Train ticks | Fit-check ticks | Terminal ticks | Total |
|---|---|---:|---:|---|---:|---:|---:|---:|
|12641|fixed32|32|0/1/2|false|512|199|129|840|
|12641|fit-stop|32|0/1/2|false|512|199|129|840|
|12643|fixed32|32|6/5/3|false|512|214|140|866|
|12643|fit-stop|24|6/6/6|**TRUE**|384|150|144|678|
|12647|fixed32|32|6/5/5|false|512|216|142|870|
|12647|fit-stop|20|6/6/6|**TRUE**|320|120|144|584|
 
Two genuinely fresh independent seeds (12643 and12647) achieve **18/18 exact free content+natural EOS** through fixed fit-only stopping, both matched 32-wave controls fail strict gate despite later fit4 checks true. 12643 first two fit passes20/24, 12647 16/20, no held information known at stop. 12647 fixed later fit gate fails24 and returns true28/32; training dynamics are nonmonotone. 12641 never qualifies fit4, both schedules identical failure. All three source pairs exact same initial raw pin, exact common training receipts, fit teacher/free rows and projector hashes at shared checkpoints; raw intermediate fit state pins differ, no exact-byte physiological path identity claim. 
   
Per qualified early stop: 12643 net188 ticks saved (-21.7%), 12647 net286 ticks saved (-32.9%), training -25%/-37.5%. Across all fixed arms2576 actual ticks vs fit-stop2102, net474/-18.4% (training1536→1216, fit629→469, terminal411→417). **4 678 distinct actual native physical CPU ticks** total. Different final dose, not equal-total-dose efficacy claim. Strong prospective independent schedule improvement (2/3 vs0/3 on this small source cohort) but not universal or production-ready; old fit gate predicts useful stop in two, no rescue for another. Both strictly admitted states preserved privately; no checkpoint bytes/links in public. Unchanged direct HKB transfer and unchanged 360-row composition protocol queued for every qualified policy owner; B/direct result not selection. Exact latest common stock raw-state/source migration is separate readiness diagnostic; no relabel of detached fallback results.
