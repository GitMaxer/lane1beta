# V47 — actual public SHD CA3 retention under high load and false recognition

02:09–02:10 UTC. Source [Storkey palimpsest memory](https://www.research.ed.ac.uk/en/publications/palimpsest-memories-a-new-high-capacity-forgetful-learning-rule-f/)
and V46 equation; SHA-pinned [public SHD](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).
Independent selected official train sample IDs (exclude V39–41
all train inventories, two disjoint seed panels). Labels/speaker
only for sample selection, no classification fit. Each actual
120-bin native DualHippocampus trajectory restored to exact
source start. Causal first informative CA3 pre-completion
population at nonempty event bin >=30; no event invented.
321 public recording streams, 320 observed patterns, one refusal,
38,520 actual local ticks, 2,531,929 input spike events. Per
seed:128 stored observations,32 never stored; native channels
isolated as in V46. 1280 actual native writer calls incl
1024 candidate replacements,120 native batched retrieval calls.
Slow-decay arm after capacity threshold multiplies by
4C/(4C+1) vs native C/(C+1); no tuning on these outcomes.

Exact stored CA3 code recall for 8-bit flip cues:
|writes|n|native|Hebb no decay|Storkey matched decay|Storkey slow decay|Storkey no decay|
|---:|---:|---:|---:|---:|---:|---:|
|8|16|9|9|13|13|13|
|32|64|5|3|8|15|16|
|64|128|13|8|18|12|1|
|128|256|8|6|12|9|0|

Thus V46 no-decay advantage does not survive heavier realistic
native input: at128 writes no-decay 0/256, mean bit accuracy .545.
Slow decay clean 39/256 vs native8/256, but 8 flips falls to9,
16 flips3. At32 writes distinct unstored code false exact recall
(8 flips) native20/33, matched Storkey22/33, slow13/33,
no decay1/33. At128 the novel denominator shrinks to **7** as
representations collide; false exact2/7 native,3/7 matched,
0/7 slow/no-decay. A zero count there is not reliable safety.
Only 62 unique bipolar codes among128 stored observations
in each owner; identical code does not establish event identity.
Native CA3 encoding alias is the key additional blocker. No
promotion into default. Next V48 measure real native multimodal
DHT context/EC disambiguation against CA3 duplicate groups.
No GPU, no language or classification performance claim.
