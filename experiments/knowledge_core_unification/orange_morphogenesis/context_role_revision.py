"""M465 independently evolving source context over frozen acquired role skills.

Keep the trained physical role bank as M0 evidence; changes to current facts
alter only local context offsets, not past acquired categories or weights.
A current source pin and monotone epoch prevent revival on exact reversion.
No target tokens or native execution permission in plans.
"""
from dataclasses import dataclass
from .factor_episode_composition import _visible,_features,_predict,pin,_canonical_role_payload
from .source_role_readback_bank import SourceExample,SourceRoleReadbackBank

@dataclass(frozen=True)
class RevisionPlan:
    owner:str
    source:str
    generation:str
    query:tuple
    codes:tuple
    roles:tuple
    supports:tuple
    execution_permitted:bool=False

class ContextRoleRevision:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable context source state')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable context source state')
        object.__delattr__(self,key)
    def __init__(self, bank, rows, offsets, *, source, epoch=0, parent=None):
        if type(bank)is not SourceRoleReadbackBank or any(w is None for w in bank.model) or not all(all(x)for x in bank.checks):raise ValueError('qualified original source/physical bank required')
        if type(source)is not str or len(source)!=64 or any(c not in 'abcdef0123456789'for c in source) or type(epoch)is not int or epoch<0:raise ValueError('current exact source version')
        rows=tuple(rows);offsets=tuple(tuple(r)for r in offsets)
        if len(offsets)!=2 or any(len(r)!=3 or any(type(v)is not int or v not in (0,1,2)for v in r)for r in offsets):raise ValueError('bounded per-role context offsets')
        if any(type(r)is not SourceExample for r in rows)or len({r.identity for r in rows})!=len(rows):raise ValueError('independent source observations')
        if {r.identity:r.visible for r in rows}!={r.identity:r.visible for r in bank.rows}:raise ValueError('same observed source domain required')
        self.bank=bank;self.rows=rows;self.offsets=offsets;self.source=source;self.epoch=epoch;self.parent=parent
        if any(self.codes(r.visible)!=r.labels for r in rows):raise ValueError('context correction inconsistent with actual observed sources')
        self.generation=pin([bank.generation,source,epoch,parent,offsets,[vars(r)for r in rows]]);self._sealed=True
    @classmethod
    def initial(cls,bank,source):
        return cls(bank,bank.rows,((0,0,0),(0,0,0)),source=source)
    def codes(self,v):
        v=_visible(v)
        return tuple((_predict(w,v,i)+self.offsets[i][v[4]])%3 for i,w in enumerate(self.bank.model))
    def revise(self,rows,*,source,expected_generation):
        if type(expected_generation)is not str or type(source)is not str or expected_generation!=self.generation or source==self.source:raise ValueError('exact current source revision and fresh source pin')
        rows=tuple(rows)
        if any(type(r)is not SourceExample for r in rows):raise ValueError('explicit source observations required')
        old={r.identity:r for r in self.rows};new={r.identity:r for r in rows}
        if len(new)!=len(rows) or set(new)!=set(old)or any(new[k].visible!=old[k].visible for k in old):raise ValueError('independent aligned source observation revision')
        offsets=[list(x)for x in self.offsets]
        for i in range(2):
            for c in range(3):
                rr=[r for r in rows if r.visible[4]==c]
                if len({r.visible for r in rr})<2:raise ValueError('independent local change support required')
                delta={(r.labels[i]-old[r.identity].labels[i])%3 for r in rr}
                if len(delta)!=1:raise ValueError('source change outside qualified local family')
                offsets[i][c]=(offsets[i][c]+next(iter(delta)))%3
        return ContextRoleRevision(self.bank,rows,offsets,source=source,epoch=self.epoch+1,parent=self.generation)
    def plan(self,visible,*,owner,generation):
        v=_visible(visible)
        if type(owner)is not str or type(generation)is not str or owner!=self.bank.owner or generation!=self.generation:raise ValueError('current source plus frozen physical owner required')
        codes=self.codes(v);supports=[]
        for i,code in enumerate(codes):
            rr=[r for r in self.bank.acquired if r.role==i and r.code==code]
            if len({r.source_case for r in rr})<2 or len({r.visible[4]for r in rr})<2:return None
            rr.sort(key=lambda r:(sum(a!=b for a,b in zip(_features(v,i),_features(r.visible,i))),r.prompt_id))
            supports.append(tuple(r.prompt_id for r in rr))
        return RevisionPlan(self.bank.owner,self.source,self.generation,v,codes,tuple(r[0]for r in supports),tuple(supports))
    def verify(self,p):
        if type(p)is not RevisionPlan or p.execution_permitted is not False or type(p.owner)is not str or type(p.source)is not str or type(p.generation)is not str or type(p.codes)is not tuple or len(p.codes)!=2 or any(type(x)is not int or not 0<=x<3 for x in p.codes) or not _canonical_role_payload(p.query,p.roles,p.supports):return False
        try:return self.plan(p.query,owner=p.owner,generation=p.generation)==p
        except ValueError:return False
    def rebind(self,p,*,old):
        if type(old)is not ContextRoleRevision or old.bank is not self.bank or self.parent!=old.generation or not old.verify(p):raise ValueError('exact previous source state required')
        q=self.plan(p.query,owner=self.bank.owner,generation=self.generation)
        if q is None or (q.codes,q.roles,q.supports)!=(p.codes,p.roles,p.supports):raise ValueError('affected local role requires new qualification')
        return q
