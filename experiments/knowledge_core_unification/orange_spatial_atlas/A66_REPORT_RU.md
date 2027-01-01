# A66 — bounded physical calibration на независимых участниках

A64 установил -1/left convention. Проверяем, улучшает ли маленькая локальная калибровка gyro law на WISDM gravity proxy: (Delta R_i=\exp[-(\omega_i-b)\Delta t_i(1+s)]), bounded bias ±.15 rad/s и scale offset ±.2. FIT finite-difference Gauss–Newton (3 шага) с ridge, CAL выбирает uncalibrated/scale/bias+scale, HELD участники полностью отдельны. Три seeds12301–3,20 FIT/15 CAL/16 HELD subjects, отдельно phone/watch, те же 1208 реальных aligned quasi-static endpoint windows, cross-device HELD перенос без дообучения. Частичный physical gravity direction proxy, не true attitude/yaw. 

|seed/device|CAL choice|held mean error before→after|cross-device before→after|
|---|---|---:|---:|
|12301 phone|scale|.04921→.04908|.03973→.03980|
|12301 watch|baseline|.03973→.03973|.04921→.04921|
|12302 phone|scale|.04726→.04738|.04511→.04511|
|12302 watch|baseline|.04511→.04511|.04726→.04726|
|12303 phone|baseline|.06082→.06082|.04145→.04145|
|12303 watch|bias+scale|.04145→.04300|.06082→.06009|

Mean six panels held .047264→.047521 (slightly worse), cross .047264→.047154 (slightly improved, inconsistent). CAL alone cannot guarantee advantage; parameter calibration may absorb dynamic acceleration/noise of endpoint proxy. Do not promote learned bias/scale as universal rotor law. Stock chronological convention remains incumbent, independent source constraints preserved. No native. 
