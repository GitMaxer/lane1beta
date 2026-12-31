# Wave17C bank profile: actual CA3 allocation does not restore content

Exposed seed11213, exact same shape 2×128, full window, same 36 balanced lessons/arm and 50257 registered vocabulary. Added existing native dendritic/onset modules in the separately declared `fullwindow_bank` profile (two modules together; not proof of individual causal contribution). Training360 ticks + evaluation360 ticks per arm = **2880 actual ticks**; rollback exact. No decoder masks, response repair or target-provided geometry.

| arm | content+EOS /18 | EOS /18 | actual selected CA3 rows ≥0 /102 observed cleanup calls | W applied path |
|---|---:|---:|---:|---:|
| stock |0|18|42|22.703563|
| bound |0|18|42|22.604076|
| Gram sham |0|18|42|22.982064|
| dense |0|18|42|22.604076|

All responses empty immediate EOS. Previous isolated fixed-window profile had all selected row -1; here six actual CA3 rows are selected, 42/102 cleanup observations per arm (remaining 60 no selected row), no additional valid expression. Bound/dense 102/102 delivered/selected hashes equal and 18/18 post observed receipts equal. Source/sham W path difference1.64% within5%; no semantic effect. Actual bank availability and physical rollout availability are **not sufficient** to learn content. This localizes next investigation to teacher/free temporal read and native content/STOP synaptic credit, rather than adding new source identity slots or increasing gain. Exact raw compressed receipts and summary. Read-only observer experiment scoped to stock/bound begins next; no default/main change.
