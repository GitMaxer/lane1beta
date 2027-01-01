# Y80: bounded acquisition curriculum forecast on actual full W
Actual common-time Y54 seed3803 full native W and 36 prior source
features; 18 incoming context2/3 original two-position historical
local error/gain/projected trajectories. Forecast *another* 18
presentations, 9 per context, max2 per source; NOT actual third
wave or native acquisition test. Exact tiled full-vocab margins,
no teacher labels in inference, no held labels in selection.
Utility current-phase softplus, prior context0/1 weighted .25,
positive old-floor violation penalty4. Compare uniform once each,
fixed random resample, current-risk and greedy benefit.
| Forecast | utility change | new positive /18 | old positive /18 | final old floor drops |
|---|---:|---:|---:|---:|
| Base |0|14|12|0|
| Uniform |+1.2366|16|13|1|
| Random |-31.9138|6|4|12|
| Risk |+.9771|18|13|1|
| Benefit |+1.2873|16|13|0|
Greedy benefit only slight improvement over uniform utility,
same coverage. Prior-floor drops occur at 14/18 intermediate
steps despite zero final drops; not a hard safety policy. Random
matched resampling harmful, risk coverage optimistic but 17/18
intermediate drops. Keep research forecast, not active curriculum.
Three tests exact tiled margin, context quota/cap and invalid input.
