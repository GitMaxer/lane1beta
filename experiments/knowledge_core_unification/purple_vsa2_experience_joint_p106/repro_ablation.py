"""One controlled ablation: omit Wave15A witnessed-content check in P101 batch.
No change to the actual memory owner or native system; local synthetic tamper.
"""
from dataclasses import replace
from hashlib import sha256
import inspect
import json
from unittest.mock import patch
import numpy as np
from ..hkb.contract import Query,decode,encode
from ..hkb.lattice import Field
from ..hkb.superposition import Page,values,address,_directory
from ..purple_vsa2_joint_trajectory_p101 import joint_trajectory as jt
from ..purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,AXES
from .test_experience_joint import setup,acquire
from .experience_joint import read
from ..hkb.bound_world import PATHS


def without_witness_guard():
    # The sole ablation is removing the explicit expected/received comparison.
    src=inspect.getsource(jt._batch)
    lo=src.index("    # Wave15A travel cross-checks")
    hi=src.index("    rows = common(",lo)
    ns=dict(vars(jt))
    exec(compile(src[:lo]+src[hi:],"<one-guard-ablation>","exec"),ns)
    return ns["_batch"]


def main():
    report=[]
    for seed in (9811,9821,9833):
        for width in (256,512):
            w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort)
            q=w.queries["held-0"];data=decode(alt(q,[(P,P),(Q,Q)]))
            for i in AXES:data["cue64"][i]=.5
            raw=encode(data);kw=dict(width=width,seed=seed)
            good=read(c,raw,v,p,PATHS[0],**kw)
            assert good.frame.status=="inferred_alternatives"
            k=(("sense",),width,seed);m=c._memory[k];addr=address(Query.parse(q))
            page=next(x for x in m.pages if any(slot.key==addr for slot in x.slots))
            slot=next(s for s in page.slots if s.key==addr)
            f=page.unbind(m.seed)[addr]
            changed=Field(tuple((i,level,(.25,.5,.25)) for i,level,_ in f.rows))
            bad=Page(page.slots,(page.vector+slot.columns(width,seed)@(values(changed)-values(f))).astype("<f8").tobytes())
            pages=tuple(bad if x is page else x for x in m.pages)
            digest=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
            for x in pages:digest.update(x.signal)
            fabricated=replace(m,pages=pages,generation=digest.hexdigest())
            assert fabricated.content_current() and fabricated.recover(addr)[0]=="recovered"
            c._memory[k]=fabricated
            with patch.object(jt,"_batch",side_effect=without_witness_guard()):
                wrong=read(c,raw,v,p,PATHS[0],**kw)
            assert wrong.frame.status=="inferred_alternatives"
            err=max(float(np.max(np.abs(np.asarray(a)-b))) for (_,a),(_,b) in zip(good.frame.marginals,wrong.frame.marginals,strict=True))
            assert err>.05
            fixed=read(c,raw,v,p,PATHS[0],**kw)
            reference=read(c,raw,v,p,PATHS[0],batched=False,**kw)
            assert fixed.frame.status==reference.frame.status=="alternative_refused"
            assert all(b.status=="interference" for b in fixed.frame.branches)
            report.append(dict(seed=seed,width=width,m_hash_valid=True,
                witnessed_status=decode(fixed.frame.navigation)["read"]["facts"]["evidence"]["status"],
                ablated=wrong.frame.status,wrong_marginal_max_error=err,fixed=fixed.frame.status,
                reference=reference.frame.status))
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__":main()
