"""Frozen schema; candidate boundary memory acquired only from fit/validation."""
import argparse,json
from .binding import learn,SpanMemory
from .run import inputs
from ..purple_vsa2_native_relation_p102.run import pairs


def check(schema,memory,data,pp,hardened=True):
    counts=dict(correct=0,wrong=0,refused=0,n=2*len(pp))
    for i,j in pp:
        for a,b in ((i,j),(j,i)):
            state=schema.parse(data[a],strict=False,memory=memory,hardened=hardened)
            k="refused" if state is None else "correct" if state.swap()==data[b] else "wrong"
            counts[k]+=1
    return counts

def main():
    p=argparse.ArgumentParser();p.add_argument("archive");p.add_argument("--exploratory",action="store_true");a=p.parse_args()
    data=inputs(a.archive);rows=[]
    def witnesses(pp):return [(data[i],data[j]) for i,j in pp]
    for g in range(4):
        v=(g+1)%4;fit=[i for i in range(4) if i not in (g,v)]
        for t in range(3):
            selected=lambda pp:[p for p in pp if p[0]%3==t]
            other=lambda pp:[p for p in pp if p[0]%3!=t]
            tr=[p for f in fit for p in other(pairs(f,"order"))]
            va=other(pairs(v,"order")); test=selected(pairs(g,"order"))
            schema=learn(witnesses(tr))
            empty=SpanMemory()
            m=empty
            for f in fit:
                m=m.acquire(schema,witnesses(other(pairs(f,"order"))),f"fit-{f}")
            new=m.acquire(schema,witnesses(va),f"validate-{v}")
            old=check(schema,m,data,test,not a.exploratory)
            post=check(schema,new,data,test,not a.exploratory)
            protected=other(pairs(g,"order"))
            rows.append(dict(group=g,template=t,empty=check(schema,empty,data,test,not a.exploratory),
                 fit=old,plus_validation=post,
                 fixed_m_repeat=check(schema,m,data,test,not a.exploratory)==old,
                 digest_changed=m.digest!=new.digest,frozen_schema=True,
                 protected_before=check(schema,m,data,protected,not a.exploratory),
                 protected_after=check(schema,new,data,protected,not a.exploratory),
                 unsupported=[schema.parse(x,strict=False,memory=new,hardened=not a.exploratory) is not None for x in data[72:]]))
    print(json.dumps(rows,indent=2,sort_keys=True))

if __name__=="__main__":main()
