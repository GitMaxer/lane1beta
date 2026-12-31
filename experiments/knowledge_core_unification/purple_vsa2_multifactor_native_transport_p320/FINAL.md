# P320 — matched three/four-axis native transport complete
Two independent actual states; owner 10957 failed prior old-output qualification, owner 12047 independently qualified before new source. Held control table (all controls share identical frozen base W and source text):

|Owner|Arm|Axis correct|Complete|Distinct physical tuples|Old correct|Ticks|
|---|---|---|---|---|---|---|
|10957|learned|[16, 16, 16] / 16 each|16/16|8|0/6|146|
|10957|offset|[8, 7, 7] / 16 each|0/16|4|0/6|146|
|10957|cyclic|[8, 8, 8] / 16 each|3/16|8|0/6|146|
|10957|mixed|[2, 1, 16] / 16 each|0/16|8|0/6|146|
|10957|zero|[8, 8, 8] / 16 each|2/16|1|0/6|146|
|12047|learned|[32, 32, 32, 32] / 32 each|32/32|16|6/6|280|
|12047|offset|[13, 17, 24, 19] / 32 each|5/32|7|6/6|280|
|12047|cyclic|[16, 16, 16, 16] / 32 each|4/32|16|6/6|280|
|12047|mixed|[4, 13, 16, 17] / 32 each|0/32|15|6/6|280|
|12047|zero|[16, 16, 16, 16] / 32 each|2/32|1|6/6|280|

Only the learned source-factor transport achieved all independent axes and full tuple coverage on both states; old qualification is valid only on 12047. 4-axis held 32/32 each, old 6/6. No evidence that this alone learns the output dictionary; P327 is separate. No runtime promotion.
