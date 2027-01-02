import hashlib,json
from benchmark_anytime_cover import *
from anytime_cover import audited_cover_escrow
LOCK2='3c73ee38f75a4bcd96a8f3a081a6c5438b9a591ea93d215e42a511b5daaae18d'
def main():
    assert hashlib.sha256((HERE/'ANYTIME_ESCROW_PROTOCOL.md').read_bytes()).hexdigest()==LOCK2
    rows=[]
    def run(kind,n,f,seed,g,common):
        for factor in (20,50,150):
            b=n*factor;r=audited_cover_escrow(g,b)
            results=list(methods(g,b))+[('escrow',(r.ok,r.audit.lower,r.audit.upper,r.work,False))]
            for name,(ok,l,u,work,exact) in results:
                assert work<=b
                rows.append(dict(kind=kind,n=n,family=f,seed=seed,cap=b,method=name,ok=ok,lower=l,upper=u,work=work,exact=exact,common=common))
    for seed in (41113,41117,41131):
        for n in (8,24,64,128):
            for f in FAMILIES:run('synthetic',n,f,seed,fixture(n,f,seed),0)
    h,oracle,*_=load_actual()
    for seed in (41113,41117,41131):
        for n in (8,24,64,128):
            for f in ('dense','sparse','functional','duplicates','chain','mixed'):
                g,common=actual(h,oracle,n,f,seed);run('actual',n,f,seed,g,common)
    (HERE/'ANYTIME_ESCROW_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
