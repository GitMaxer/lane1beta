import random
from experiments.knowledge_core_unification.yellow.y578.lazy import select as sequential,key,ident
from experiments.knowledge_core_unification.yellow.y586.best_first import select

def panels(seed,ns=500):
    rng=random.Random(seed)
    for i in range(ns):
        s=[];results={}
        for z in range(rng.randrange(1,9)):
            x=dict(subset=(z//3,),mass=(rng.randrange(1,4),2),edge=(z,),edge_cost=(rng.randrange(0,4),2));s.append(x)
            n=rng.randrange(0,9);status=rng.choice(('refused','qualified','partial_or_missing_refusal'));results[ident(x)]=(n,status)
        rng.shuffle(s);yield s,results

def evaluate(fn,ss,data):
    counts=[0,0]
    def result(s,n,status):return dict(**s,status=status,cost_tonic=n,cost_branch=s['mass'])
    def probe(s):
        counts[0]+=1;n,status=data[ident(s)]
        if status=='partial_or_missing_refusal':return dict(status=status)
        return dict(status='prepared_full_conditional',minimum_units=n,zero_result=result(s,n,status) if n==0 else None)
    def active(s,p):
        counts[1]+=1;n,status=data[ident(s)];assert n==p['minimum_units'];return result(s,n,status)
    w,proof=fn(ss,probe,active);return w,counts,proof

def test_exact_best_first_500_oracle_and_never_more_stage_calls():
    for ss,data in panels(586):
        old,oc,_=evaluate(sequential,ss,data);new,nc,_=evaluate(select,ss,data)
        qual=[s for s in ss if data[ident(s)][1]=='qualified'];truth=min(qual,key=lambda s:key(s,data[ident(s)][0]),default=None)
        assert (ident(new) if new else None)==(ident(truth) if truth else None)==(ident(old) if old else None)
        assert nc[0]==oc[0] and nc[1]<=oc[1]

def test_refine_before_positive_preview():
    a=dict(subset=(0,),mass=(1,1),edge=(1,),edge_cost=(0,1));b=dict(subset=(0,),mass=(1,1),edge=(2,),edge_cost=(1,1))
    data={ident(a):(5,'qualified'),ident(b):(1,'qualified')}
    _,old,_=evaluate(sequential,[a,b],data);w,new,p=evaluate(select,[a,b],data)
    assert ident(w)==ident(b) and old==[2,2] and new==[2,1] and any(x['status']=='skip_active_after_stock' and x['id']==ident(a) for x in p)
