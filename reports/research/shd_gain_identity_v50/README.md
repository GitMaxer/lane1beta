# V50 — causal channel-gain normalization for native episodic identity

02:15–02:17 UTC. [Auditory contrast gain control](https://www.nature.com/articles/s41467-019-14163-5),
[dynamic contrast adaptation](https://www.nature.com/articles/s41467-023-40477-6),
[2026 gain-adaptive recurrence](https://www.nature.com/articles/s41467-026-73032-0)
motivate a new local computational comparator, not reproduction
of biological model. Nonnegative encoded bin x, causal
m_t=max(m_(t-1),x_t), output 0.5*round(256*x_t/m_t)/256
(zero when m=0). Persistent FP64 maximum only:32 scalars /
256B per-channel or1/8B global matched comparator, no labels,
future samples, learnt weights, or native scheduler changes.
Positive constant channel factors cancel in ideal arithmetic;
fixed quantization makes invariance measurable, can alias
patterns or suppress amplitude semantics.

Independent public SHD subset, all prior samples excluded.
Two owners per input mode, 120 stored/40 novel sample IDs,
three actual physical views each, 3 modes raw/global/channel.
360 actual native receiver DHT writes,190,080 local source ticks,
9,950,175 input event presentations. One duration exclusion
recorded before native presentation. Baseline as V48,
±10% constant channel scale and switched scale (at bin15 invert
factor), matched actual event bin >=30, no gain calibration
from future. Native current DHT full ranking and fixed .025
margin (not selective safety). No refusals in final panel.

| view/mode | stored top1/120 | accepted correct/wrong | novel false/40 | exact normalized input=base/160 |
|---|---:|---:|---:|---:|
|base/raw|120|120/0|11|160|
|base/global|120|120/0|11|160|
|base/channel|120|120/0|14|160|
|constant/raw|30|22/26|14|0|
|constant/global|32|23/31|14|0|
|constant/channel|120|120/0|14|160|
|switch/raw|33|24/37|15|0|
|switch/global|33|24/40|16|0|
|switch/channel|33|28/24|12|0|

Strong conditional causal gain invariance; all160 actual
normalized input streams exact under constant gain, native
retrieval follows. Not a general speech or noise solution:
changing gain fails and novelty acceptance persists (14/40).
CA3 code duplicates remain (39/38 unique channel codes among60).
No default change, no GPU/energy claim. Two focused tests.
Next V52 leaky causal max (two predeclared decay timescales),
fresh panel with fixed V49 selective policy, check adaptation
after switch and risk/coverage cost.
