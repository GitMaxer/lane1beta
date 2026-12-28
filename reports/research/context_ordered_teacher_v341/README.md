# V341 actual competing-context ordered residual teacher fit

Actual full native 50,257-token readout, six competing within-owner context/object facts; 48 physical training ticks, targets only attached to original teacher cases. The native, consistent and angle-control query preparation modes use independently observed train-only teacher features, same native owner and same test prompts. Exact group repeats original prompt; paraphrase group is a new surface form, not new fact. No target routing or EOS mask. 
   
|Mode|First teacher|EOS teacher|Exact free|Paraphrase free|Physical teacher ticks|
|---|---:|---:|---:|---:|---:|
|native|6/6|0/0|0/6|0/6|66|
|consistent|6/6|0/0|0/6|0/6|66|
|angle_control|6/6|0/0|0/6|0/6|66|

Inspect missing-pair and object-only cases in raw receipts; separation alone does not solve generalization or eventless EOS. Source: [SpikingLM, ICML 2026](https://proceedings.mlr.press/v306/liang26ae.html); native ordered residual existed before this test.

Raw machine-readable receipts: [summary.json](summary.json), [raw.json](raw.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
