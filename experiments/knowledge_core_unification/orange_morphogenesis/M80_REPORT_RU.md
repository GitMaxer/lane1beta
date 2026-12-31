# M80 — дополнительное измеренное окно при неуверенном текущем состоянии
HAPT CC BY4.0, same participants/folds and source cues M76. Actual disjoint 64-frame pre-window with 64-frame gap within same verified stable posture surrounding source event. Correlated observations from same physical episode, not independent evidence. Offline simulated request only when near state ambiguous; calibrate secondary support on independent participant CAL, require intersection singleton, avoid overriding already resolved same-state. All 144 held physical sources have valid extra window.
|Arm|correct/288|wrong|refuse|same-state invalid/288|unsupported/3456|
|---|---:|---:|---:|---:|---:|
|near strict|134|0|154|0|17|
|active secondary|140|2|146|2|18|
326 simulated requests for 77 unique physical windows, no unavailable. MSE .19547→.18570; +6 true but introduces2 wrong/2 same-state false, no universal improvement. Do not silently relax strict gate; investigate active acquisition of genuinely complementary evidence rather than correlated earlier frame. JSON M80_SECONDARY_CONTEXT_RESULTS.json.
