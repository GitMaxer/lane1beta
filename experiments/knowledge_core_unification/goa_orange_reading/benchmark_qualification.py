"""R01-b: three typed source receipts, one live qualification census."""
from __future__ import annotations
import argparse,json,statistics,time
from pathlib import Path
import numpy as np
from .fixtures import make_bank,activation
from .reading import LocalReadingSession
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode


class CountingBank(NativeKnowledgeCore):
    calls=0
    @property
    def pages(self):
        self.calls+=1
        return super().pages


def run(seed,width,n,groups,repeats):
    b,rng=make_bank(seed,width,n,zones=8,bank_type=CountingBank);pages=b.pages
    sess=LocalReadingSession(b);examples=[]
    for i in range(groups):
        choice=rng.choice(n,3,replace=False)
        if i%2==0:choice[:]=choice[0]
        code=HarmonicCode(b.layout,tuple(pages[int(j)].code.fields[k] for k,j in enumerate(choice)))
        a=activation(b,code)
        r=tuple(sess.read(code,a,active=(k,),limit=1,threshold=-1) for k in range(3))
        assert all(x.hits and x.hits[0].page is pages[int(j)] for x,j in zip(r,choice))
        examples.append(r)
    results={m:dict(ms=[],page_calls=0,fingerprint_bytes=0,groups=0) for m in ('single','batch')}
    for repeat in range(repeats):
        for i,r in enumerate(examples):
            for mode in ('single','batch') if (repeat+i)%2 else ('batch','single'):
                start=time.perf_counter_ns();old=b.calls
                q=sess.qualify_results(*r) if mode=='batch' else tuple(sess.qualify_result(x) for x in r)
                elapsed=time.perf_counter_ns()-start
                assert all(a is x for a,x in zip(q,r)) and len(q)==len(r)
                m=results[mode];m['ms'].append(elapsed/1e6);m['page_calls']+=b.calls-old;m['groups']+=1
                hits=[h for x in r for h in x.hits]
                m['fingerprint_bytes']+=sum(h.page.payload.nbytes for h in hits) if mode=='single' else sum(h.page.payload.nbytes for h in {h.source:h for h in hits}.values())
    for m in results.values():m['median_ms']=statistics.median(m.pop('ms'))
    assert results['single']['page_calls']==3*groups*repeats and results['batch']['page_calls']==groups*repeats
    return dict(seed=seed,width=width,pages=n,distinct_triplets=groups,identical_source_triplets=groups//2,
                read_only_revision=b.revision,results=results,parity=groups*repeats*3)


def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',type=int,default=16);p.add_argument('--repeats',type=int,default=5);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=dict(scope='detached native source qualification only; scoring excluded from timing; instrumented actual bank.pages accessor calls',
           panels=[run(s,w,n,a.groups,a.repeats) for s,w,n in ((73301,256,512),(73303,512,2048),(73307,256,4096))])
    data=json.dumps(r,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
