"""Follow-up isolation: no shared content BPE between four answer classes.

Same prompts, native 3-BPE final + true 2-BPE prefix, fixed 4-ms dwell.
This changes the lesson/output panel, NOT a direct paired comparison of
accuracy to the shared-token panel. Check native tokenizer disjointness.
"""
import argparse,sys
from pathlib import Path
import native_dendritic as w3
REPL={"caution is needed":"caution requires attention",
      "routine is fine":"routine remains normal",
      "sender is first":"sender gives letter",
      "receiver is second":"receiver accepts parcel"}
original=w3.make_inputs
def qualified(core):
    model,packets,receipts,cases=original(core)
    seen=set()
    for txt in REPL.values():
        ids=core.encode_text(txt)
        if len(ids)!=3 or seen.intersection(ids):raise RuntimeError("actual BPE classes must be disjoint")
        seen.update(ids)
    return model,packets,receipts,cases

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    p.add_argument("--modes",nargs="+",choices=w3.MODES,default=["stock","typed"])
    a=p.parse_args()
    w3.CASES=tuple((*x[:-1],REPL[x[-1]]) for x in w3.CASES)
    w3.make_inputs=qualified
    with a.out.open("x",encoding="utf-8") as f:
        for seed in a.seeds:w3.run(seed,"cpu",w3.ROOT,f,a.modes,1,480.)
if __name__=="__main__":main()
