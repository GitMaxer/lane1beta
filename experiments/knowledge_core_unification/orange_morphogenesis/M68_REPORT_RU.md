# M68 — transfer external human semantic prior to physical knowledge (negative)
SICK non-commercial CC BY-NC-SA 3.0 prior M67, HAPT [source](https://doi.org/10.24432/C54G7M) CC BY4.0, same six held participant/author formulation splits and full sentence native BPE input M66. Fixed external prior independent of HAPT FIT, local bounded PSD adaptation selected HAPT CAL. Random same SICK vocabulary projection control. No external model APIs or source payload published.
|arm|unseen root correct/360|action audit/360|physical MSE|qualified good/wrong/refuse|unsupported accepted/72|
|---|---:|---:|---:|---:|---:|
|native|204|79|3.45032|11/3/346|1|
|SICK prior|120|91|4.38707|3/0/357|0|
|SICK + physical metric|141|64|4.37572|3/2/355|0|
|SICK vocabulary random|145|93|3.81361|0/9/351|1|
Relatedness training on genuine annotations clearly improved SICK itself, **does not transfer reliably to grounded physical operator semantics**; likely conflates inverse actions and broader relatedness, and domain/wording gap. Do not activate prior. Need independently typed roles/direction/polarity, not just relatedness. JSON M68_SEMANTIC_PRIOR_TRANSFER.json.
