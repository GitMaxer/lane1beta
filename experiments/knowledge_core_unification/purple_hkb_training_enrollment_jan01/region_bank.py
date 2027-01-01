"""Explicit multidimensional context region on actual sourced prefix coordinates.
The old complement may cover every marginal coordinate, including all new
marginals. Distinguish *conjunction*, not single-axis support or score.
Independent region fit/cal/guard, one source CAS, no cross-boundary fallback.
"""
from dataclasses import dataclass
import json
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route
from ..purple_hkb_deep_law_jan01.models import SHAPE,spec_bytes
from ..purple_shared_law_jan01.exchange import _keys,binding,H
from .packed import PackedLaw
from .enrollment import selected,pin,PACK_BUILD_WORKSPACE
from .consolidation import Guard,evaluate
from .exchange import issue as law_issue
from .branch_bank import Bank

@dataclass(frozen=True,slots=True)
class Region:
    clauses:tuple
    def __post_init__(self):
        c=self.clauses;require(type(c)is tuple and 2<=len(c)<=len(SHAPE),'explicit multidimensional conjunction')
        axes=tuple(a for a,s in c);require(tuple(sorted(set(axes)))==axes and all(type(a)is int and 0<=a<len(SHAPE)for a in axes),'canonical unique typed axes')
        for a,s in c:require(type(s)is tuple and 0<len(s)<SHAPE[a]and tuple(sorted(set(s)))==s and all(type(x)is int and 0<=x<SHAPE[a]for x in s),'nontrivial typed region clause')
    def contains(self,cell):
        require(type(cell)is tuple and len(cell)==len(SHAPE)and all(type(x)is int and 0<=x<n for x,n in zip(cell,SHAPE,strict=True)),'typed actual prefix coordinates')
        return all(cell[a]in s for a,s in self.clauses)

class RegionBank:
    @classmethod
    def admit(cls,old,new,region,old_guard,new_guard):
        require(type(old)is PackedLaw and type(new)is PackedLaw and type(region)is Region and old.current()and new.current()and old.observer is new.observer and old.feature==new.feature,'actual one source independent context laws')
        require(spec_bytes(old.spec)+spec_bytes(new.spec)<=4096,'bounded combined independent operators')
        require(type(old_guard)is Guard and type(new_guard)is Guard and old_guard.feature==new_guard.feature==old.feature,'independent current guard sources')
        a,_=selected(old.observer,old.feature,old.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);b,_=selected(new.observer,new.feature,new.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
        require(not(set(a.members)&set(b.members)or set(a.cells)&set(b.cells))and all(not region.contains(x)for x in a.cells)and all(region.contains(x)for x in b.cells),'actual training cells strictly separated by conjunction')
        # The old and new training partitions are independently protected.
        ox,oy,og,oe,oc=old_guard.panel(old.observer,a);nx,ny,ng,ne,nc=new_guard.panel(new.observer,b)
        require(not(oc&nc or og&ng or oe&ne)and all(not region.contains(tuple(map(int,x)))for x in ox)and all(region.contains(tuple(map(int,x)))for x in nx),'actual independent guard region and lineage')
        # Also exclude cross-branch training leakage from either independent guard.
        require(not any(x in b.cells for x in oc)and not any(x in a.cells for x in nc)and not any(x in b.groups for x in og)and not any(x in a.groups for x in ng)and not any(x in b.entities for x in oe)and not any(x in a.entities for x in ne),'guard and all training source data independent')
        mo=evaluate(old.spec,a.support,ox,oy);mn=evaluate(new.spec,b.support,nx,ny);require(mo['qualified']and mn['qualified']and old.current()and new.current()and old_guard.current()and new_guard.current(),'independent held guard admission')
        out=object.__new__(cls);out.old=old;out.new=new;out.observer=old.observer;out.region=region;out._seal();return out,dict(old_guard=mo,new_guard=mn,source_disjoint=True,old_marginal_support=a.support,new_marginal_support=b.support,model_bytes=spec_bytes(old.spec)+spec_bytes(new.spec))
    def _seal(self):self._issued=(self.old,self.new,self.observer,self.region)
    def current_source(self):
        require(all(a is b for a,b in zip(self._issued,(self.old,self.new,self.observer,self.region),strict=True))and self.old.observer is self.observer and self.new.observer is self.observer,'changed actual region authority');return self.observer.body._state()
    write=Bank.write
    follow_external=Bank.follow_external
    def confirm_new(self,guard):
        self.current_source();prior=self.new;require(type(guard)is Guard and guard.feature==prior.feature,'explicit independent current region guard')
        q,_=selected(self.observer,prior.feature,prior.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);require(all(self.region.contains(c)for c in q.cells),'selected source no longer within declared region')
        x,y,*_=guard.panel(self.observer,q);require(all(self.region.contains(tuple(map(int,c)))for c in x)and evaluate(prior.spec,q.support,x,y)['qualified'],'independent current new region guard refusal')
        self.new=prior.requalify();self._seal();require(prior.retired and self.new.current()and self.old.current(),'fresh local context handle');return self.new.digest
    def exchange(self,queries):
        require(type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f==self.old.feature for _,f in queries),'typed bounded context query')
        st=self.current_source();g=self.observer.body;o=g.owner;before=binding(g);groups={'old':[],'new':[],'unresolved':[]};routes={}
        for i,(req,f)in enumerate(queries):
            ka,kb,target=_keys(req);name='unresolved';cell=None
            if target[3]in SCHEMA and SCHEMA[target[3]]==(target[4],target[6]):
                for k in (ka,kb):
                    if k not in routes:routes[k]=route(o,k)
                a,b=routes[ka],routes[kb]
                if a is not None and b is not None and same(a.after,b.before):
                    try:cell=coordinates(a.row,b.row,target,o.roles)
                    except ValueError:cell=None
                    if cell is not None:name='new'if self.region.contains(cell)else'old'
            groups[name].append((i,(req,f),cell))
        results=[None]*len(queries);proofs=[]
        for name,rows in groups.items():
            if not rows:continue
            law=self.new if name=='new'else self.old;d=json.loads(law_issue(self.observer,law,tuple(x[1]for x in rows)));require(d['binding']==before,'cross-cut region result')
            for (i,q,cell),r in zip(rows,d['results'],strict=True):
                require(name!='unresolved' or r['result']['status']!='hypothesis','unlocated query cannot create a hypothesis');results[i]=dict(r,selected_context=name,actual_cell=cell)
            proofs.append(dict(context=name,positions=tuple(x[0]for x in rows),training_scope=d['training_scope'],request_sha=d['request_sha']))
        require(all(x is not None for x in results)and self.current_source()==st and binding(g)==before,'incomplete/current region assembly')
        return encode(dict(type='purple.explicit-context-conjunction.v1',binding=before,request_sha=H(encode([(_keys(r),f)for r,f in queries])),selector=self.region.clauses,components=proofs,results=results,source_authority=False,execution_permitted=False))
    def verify(self,prior,queries):
        try:return type(prior)is bytes and prior==self.exchange(queries)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
