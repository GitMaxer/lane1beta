"""Local HKB dependency freshness under repeated unrelated writes."""
import json,lzma,time
from pathlib import Path
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.example import packet,witness
from .engine import *
from .prepared import *
from .hkb_bridge import BoundOperatorReader

def run(seed,n):
    r=np.random.default_rng(seed)
    ids=tuple([f'l{i}'for i in range(n)]+[f'r{i}'for i in range(n)]+['held','ext'])
    b=KnowledgeBody('journal-'+str(seed),ids,{'give':('agent','patient')})
    for i in range(n):
        for j in range(2):b.write(witness(f's{i}-{j}',f'g{i}-{j}',event=f'e{i}',left=f'l{i}',right=f'r{i}'))
    fit=[packet(f'l{i}')for i in range(n//2)];cal=[packet(f'l{i}')for i in range(n//2,n)]
    frame=KnowledgeFrame(r.normal(size=64))
    reader=PreparedResonator(OperatorBank({},{}),frame,[ZonePage(Program('raw',(),'object'),r.normal(size=(24,4)))])
    policies={name:BoundOperatorReader(b,reader,fit,cal,cache_dependencies=(name!='direct'),journal_locality=(name=='journal'))for name in ('direct','epoch','journal')}
    rows=[];changes={}
    for i in range(40):
        if i<32:
            # One fresh unrelated other-location event per epoch. Half later
            # read held identity, half observed source, all dependencies same.
            b.write(witness(f'u{i}',f'ug{i}',event=f'u{i}',left='ext',right='held',context='evening',time=2))
        elif i==32:
            changes['compete']=b.write(witness('compete','cg',event='new-event',left='l0',right='ext'))
        elif i==34:b.revoke(changes['compete'].receipt)
        elif i==36:
            changes['conflict']=b.write(witness('cross','xg',event='e0',left='l0',right='ext',context='evening',time=2))
        elif i==38:b.revoke(changes['conflict'].receipt)
        q=packet('l0' if i%2==0 else 'held');rec={}
        for name in r.permutation(tuple(policies)):
            t=time.perf_counter_ns();x=policies[name].read(q,frame,[1]);rec[name]=(x,(time.perf_counter_ns()-t)/1000)
        ref=rec['direct'][0]
        for name in ('epoch','journal'):
            z=rec[name][0]
            assert z.hkb.evidence==ref.hkb.evidence and z.operator_status==ref.operator_status
            assert (z.resonance is None)==(ref.resonance is None)
            if z.resonance is not None:assert np.array_equal(z.resonance.values,ref.resonance.values)
        rows.append(dict(step=i,status=ref.operator_status,evidence=ref.hkb.evidence.status,us={k:v[1]for k,v in rec.items()},exact=True))
    return dict(seed=seed,n=n,rows=rows,checks={k:v.dependency_reads for k,v in policies.items()},journal_scans=policies['journal'].journal_entries_checked)
def main():
    rows=[run(s,n)for s in (13627,13633,13649)for n in (8,32)]
    Path(__file__).with_name('hkb_journal_evidence.json.xz').write_bytes(lzma.compress(json.dumps(rows).encode()))
    for n in (8,32):
        g=[x for x in rows if x['n']==n];v=[r for x in g for r in x['rows']if r['step']<32]
        print(n,len(v),{name:sum(x['checks'][name]for x in g)for name in ('direct','epoch','journal')},
              {name:round(float(np.median([x['us'][name]for x in v])),2)for name in ('direct','epoch','journal')},
              'journal scans',sum(x['journal_scans']for x in g))
if __name__=='__main__':main()
