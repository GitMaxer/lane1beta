"""Preserve old qualified operator; admit a separate explicit new context.
Both depend on actual source scope. New-only source revoke cannot retire
old enrollment; no fallback across domain boundary after new retirement.
"""
import json,numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route
from ..purple_hkb_deep_law_jan01.models import SHAPE,spec_bytes
from ..purple_shared_law_jan01.exchange import _keys,binding,H
from .enrollment import selected,pin,PACK_BUILD_WORKSPACE
from .packed import PackedLaw
from .projected_law import ProjectedLaw
from .dormant import Dormant
from .consolidation import Manager,Proposal
from .exchange import issue as law_issue

class BranchManager:
    def __init__(self,old):
        self.manager=Manager(old)
    @property
    def old(self):return self.manager.law
    def propose(self,*args,**kw):return self.manager.propose(*args,**kw)
    def commit_branch(self,p,*,axis,categories):
        m=self.manager;old=m.law
        require(type(axis)is int and 0<=axis<len(SHAPE)and type(categories)is tuple and 0<len(categories)<=SHAPE[axis]and tuple(sorted(set(categories)))==categories and all(type(x)is int and 0<=x<SHAPE[axis]for x in categories),'explicit structural branch selector')
        require(not(set(categories)&set(old.selection.support[axis])),'new branch cannot replace old admitted context')
        require(type(p)is Proposal and p is m._pending and p.old is old and p.admissible and p.spec is not None and m._pending_snapshot==(p.spec,p.members,p.selection_semantic,p.selection_provenance,p.admissible),'actual separately qualified proposal only')
        require(old.current()and pin(old.observer)==p.source and p.old_guard.current()and p.new_guard.current(),'old/guard source changed: explicit new proposal')
        q,_=selected(old.observer,old.feature,p.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
        require((q.semantic,q.provenance)==(p.selection_semantic,p.selection_provenance)and set(categories)<=set(q.support[axis]),'actual candidate enrollment/support changed')
        ox,oy,*_=p.old_guard.panel(old.observer,q);nx,ny,*_=p.new_guard.panel(old.observer,q)
        require(all(int(v)not in categories for v in ox[:,axis])and all(int(v)in categories for v in nx[:,axis]),'actual independent guarded context mismatch')
        metrics=m._guards(p.spec,q,p.old_guard,p.new_guard);require(metrics['guard_pass'],'independent current guard no longer passes')
        require(spec_bytes(old.spec)+spec_bytes(p.spec)<=4096,'bounded combined independent operator cap')
        new=PackedLaw._build(old.observer,old.feature,p.members,p.spec,old.serial+1)
        require(old.current()and new.current()and p.old_guard.current()and p.new_guard.current(),'source changed before branch admission')
        # Original exact old capability remains live. This is a new bounded
        # branch proof, not a whole-operator replacement.
        bank=Bank(old,new,axis,categories);m._pending=None;m._pending_snapshot=None
        return bank,metrics

class Bank:
    def __init__(self,old,new,axis,categories):
        require(type(old)is PackedLaw and type(new)in (PackedLaw,ProjectedLaw,Dormant) and old.current()and (new.current()or type(new)is Dormant) and old.observer is new.observer and old.feature==new.feature,'actual one source separate current operators')
        require(not(set(categories)&set(old.selection.support[axis]))and (type(new)is Dormant or set(categories)<=set(new.selection.support[axis]))and spec_bytes(old.spec)+spec_bytes(new.spec)<=4096,'disjoint old/new branch policy and model budget')
        require(type(new)is not ProjectedLaw or new.spec.support[axis]==categories,'projected branch exact declared scope')
        self.old=old;self.new=new;self.observer=old.observer;self.axis=axis;self.categories=categories;self._seal()
    def _seal(self):self._issued=(self.old,self.new,self.observer,self.axis,self.categories)
    def current_source(self):
        require(self._issued[0]is self.old and self._issued[1]is self.new and self._issued[2]is self.observer and self._issued[3:]==(self.axis,self.categories) and self.old.observer is self.observer and self.new.observer is self.observer,'changed branch authority')
        return self.observer.body._state()
    def write(self,ops):
        self.current_source();o=self.observer.owner;g=self.observer.body;prior=o._atlas._state;n=len(o._journal);before=pin(self.observer)
        z=self.observer.write(tuple(ops));count=len(o._journal)-n
        if before!=pin(self.observer):a=self.old.advance(prior,g.transition);b=self.new.advance(prior,g.transition)
        else:a=b=dict(status='unchanged_source',source_replayed=False)
        require(len(o._journal)==n+count and not a['source_replayed']and not b['source_replayed'],'branch replayed actual source mutation')
        return dict(status=z[0].status,mutations=count,old=a,new=b)
    def follow_external(self,prior,transition):
        # The enclosing owner has already performed its one actual source
        # CAS and synchronized the same observer. No alternate source write.
        self.current_source();o=self.observer.owner;n=len(o._journal)
        a=self.old.advance(prior,transition);b=self.new.advance(prior,transition)
        require(len(o._journal)==n and not a['source_replayed']and not b['source_replayed'],'external branch replayed actual source')
        return dict(old=a,new=b,source_replayed=False)
    def confirm_old(self):
        self.current_source();old=self.old;self.old=old.requalify();self._seal();require(old.retired and self.old.current(),'fresh original context capability')
        return self.old.digest
    def confirm_new(self):
        self.current_source();old=self.new;self.new=old.requalify();self._seal();require(old.retired and self.new.current(),'fresh new context capability')
        return self.new.digest
    def exchange(self,queries):
        require(type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f==self.old.feature for _,f in queries),'typed bounded branch query')
        st=self.current_source();g=self.observer.body;o=g.owner;before=binding(g)
        groups={'old':[],'new':[],'unresolved':[]};routes={}
        for i,(req,f)in enumerate(queries):
            ka,kb,target=_keys(req);selected='unresolved';cell=None
            if target[3]in SCHEMA and SCHEMA[target[3]]==(target[4],target[6]):
                for k in (ka,kb):
                    if k not in routes:routes[k]=route(o,k)
                a,b=routes[ka],routes[kb]
                if a is not None and b is not None and same(a.after,b.before):
                    try:cell=coordinates(a.row,b.row,target,o.roles)
                    except ValueError:cell=None
                    if cell is not None:selected='new'if cell[self.axis]in self.categories else'old'
            groups[selected].append((i,(req,f),cell))
        results=[None]*len(queries);proofs=[]
        for name,rows in groups.items():
            if not rows:continue
            # A missing prefix cannot be used to choose a new context; old
            # evaluator still allows an independently actual target fact and
            # otherwise refuses due missing prefix/no current law. No new
            # output is chosen by comparing learned predictions.
            law=self.new if name=='new'else self.old
            d=json.loads(law_issue(self.observer,law,tuple(x[1]for x in rows)))
            require(d['binding']==before,'cross-cut branch result')
            for (i,q,cell),r in zip(rows,d['results'],strict=True):
                require(name!='unresolved' or r['result']['status']!='hypothesis','unlocated query cannot create a hypothesis')
                results[i]=dict(r,selected_context=name,actual_cell=cell)
            proofs.append(dict(context=name,positions=tuple(x[0]for x in rows),training_scope=d['training_scope'],request_sha=d['request_sha']))
        require(all(x is not None for x in results)and self.current_source()==st and binding(g)==before,'incomplete/current branch assembly')
        return encode(dict(type='purple.explicit-context-branch.v1',binding=before,request_sha=H(encode([(_keys(r),f)for r,f in queries])),selector=dict(axis=self.axis,categories=self.categories),components=proofs,results=results,source_authority=False,execution_permitted=False))
    def verify(self,prior,queries):
        try:return type(prior)is bytes and prior==self.exchange(queries)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
