"""Independent HKB source-complete issuance and adversarial omissions."""
from time import perf_counter
from statistics import median
import json
from .test_complete import fixture,substitute
from .complete import CompleteSession
from ..hkb.bound_world import HOME
from ..hkb.sealed_read import SealedMemory
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Session


def run():
    out=[]
    for seed in (18511,18517,18521):
        for width in (256,512):
            w,m,rs=fixture(seed,width);seal=SealedMemory(m);base=Session(seal,w.body)
            t=perf_counter();checked=CompleteSession(seal,w.body);issue=(perf_counter()-t)*1e3
            a=[];b=[];status=[]
            for i in range(12):
                order=(('base',base,a),('complete',checked,b)) if i%2==0 else (('complete',checked,b),('base',base,a))
                pair={}
                for name,reader,times in order:
                    t=perf_counter();v=reader.query(rs,top_k=1);times.append((perf_counter()-t)*1e3);pair[name]=v
                assert pair['base']==pair['complete'];status.append(pair['complete'].status)
            key=(*HOME,'sense','agent','duplicate','patient');bad=[]
            for remove in (True,False):
                forged=substitute(m,key,remove);sealed=SealedMemory(forged)
                original=Session(sealed,w.body).query(rs,top_k=1).status
                try:CompleteSession(sealed,w.body);guard='accepted'
                except ValueError as exc:guard=str(exc)
                bad.append(dict(remove=remove,self_consistent=forged.content_current(),original=original,guard=guard))
            assert all(x=='ambiguous' for x in status)
            assert all(x['guard']!='accepted' for x in bad)
            out.append(dict(seed=seed,width=width,addresses=checked.issued.count,pages=len(m.pages),
                            cold_issue_ms=issue,old_read_median_ms=median(a),checked_read_median_ms=median(b),
                            equal=12,attacks=bad))
    return out

if __name__=='__main__':print(json.dumps(run(),indent=2))
