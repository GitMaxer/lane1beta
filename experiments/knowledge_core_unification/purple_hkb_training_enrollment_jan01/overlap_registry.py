"""Multiple independent context regions with explicit overlap ambiguity.
Never choose a candidate just because another region has retired, never
average incompatible hypotheses. Actual observed target precedes proposals.
"""
import json
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route
from ..purple_hkb_deep_law_jan01.models import spec_bytes
from ..purple_shared_law_jan01.exchange import _keys,binding,H
from .packed import PackedLaw
from .enrollment import selected,PACK_BUILD_WORKSPACE,pin
from .consolidation import Guard,evaluate
from .exchange import issue as law_issue
from .region_bank import Region

class OverlapRegistry:
    @classmethod
    def admit(cls,laws,regions,guards):
        require(type(laws)is tuple and 2<=len(laws)<=4 and type(regions)is tuple and type(guards)is tuple and len(laws)==len(regions)==len(guards),'bounded explicit independent region registry')
        obs=laws[0].observer;f=laws[0].feature
        require(all(type(l)is PackedLaw and l.current()and l.observer is obs and l.feature==f for l in laws)and all(type(r)is Region for r in regions)and len(set(regions))==len(regions)and sum(spec_bytes(l.spec)for l in laws)<=4096,'one actual source and bounded operator budget')
        qs=[];ps=[];metrics=[]
        for law,region,guard in zip(laws,regions,guards,strict=True):
            q,_=selected(obs,f,law.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);require(all(region.contains(c)for c in q.cells),'actual selected region support')
            require(type(guard)is Guard and guard.feature==f,'actual independent current guard');x,y,g,e,c=guard.panel(obs,q);require(all(region.contains(tuple(map(int,z)))for z in x),'actual guard within region');v=evaluate(law.spec,q.support,x,y);require(v['qualified'],'actual independent local guard refused');qs.append(q);ps.append((g,e,c));metrics.append(v)
        for i,q in enumerate(qs):
            for j,z in enumerate(qs):
                if i==j:continue
                require(not(set(q.members)&set(z.members)or set(q.cells)&set(z.cells)),'independent enrollment rosters')
                g,e,c=ps[i];require(not(c&set(z.cells)or g&set(z.groups)or e&set(z.entities)),'guards independent from all fitted sources')
                h,k,m=ps[j];require(not(g&h or e&k or c&m),'independent guards')
        require(all(l.current()for l in laws)and all(g.current()for g in guards),'source changed during region admission')
        obj=object.__new__(cls);obj.laws=laws;obj.regions=regions;obj.observer=obs;obj._seal();return obj,metrics
    def _seal(self):self._issued=(self.laws,self.regions,self.observer)
    def current_source(self):
        require(all(a is b for a,b in zip(self._issued,(self.laws,self.regions,self.observer),strict=True))and all(l.observer is self.observer for l in self.laws),'changed actual registry authority');return self.observer.body._state()
    def write(self,ops):
        self.current_source();o=self.observer.owner;g=self.observer.body;prior=o._atlas._state;n=len(o._journal);before=pin(self.observer);z=self.observer.write(tuple(ops));count=len(o._journal)-n
        updates=tuple(l.advance(prior,g.transition)for l in self.laws)if before!=pin(self.observer)else tuple(dict(status='unchanged_source',source_replayed=False)for _ in self.laws)
        require(len(o._journal)==n+count and all(x['source_replayed']is False for x in updates),'one actual source mutation');return dict(status=z[0].status,mutations=count,regions=updates)
    def follow_external(self,prior,transition):
        self.current_source();o=self.observer.owner;n=len(o._journal);updates=tuple(l.advance(prior,transition)for l in self.laws);require(len(o._journal)==n and all(x['source_replayed']is False for x in updates),'derived region registry cannot replay source');return dict(regions=updates,source_replayed=False)
    def confirm(self,i,guard):
        self.current_source();require(type(i)is int and 0<=i<len(self.laws)and type(guard)is Guard,'explicit local independent requalification')
        prior=self.laws[i];require(prior.retired and guard.feature==prior.feature,'explicit retired context only');q,_=selected(self.observer,prior.feature,prior.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);require(all(self.regions[i].contains(c)for c in q.cells),'actual selected context changed');x,y,*_=guard.panel(self.observer,q);require(all(self.regions[i].contains(tuple(map(int,c)))for c in x)and evaluate(prior.spec,q.support,x,y)['qualified'],'independent current guard refused');z=prior.requalify();self.laws=self.laws[:i]+(z,)+self.laws[i+1:];self._seal();require(z.current(),'explicit local capability');return z.digest
    def exchange(self,queries):
        require(type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f==self.laws[0].feature for _,f in queries),'typed bounded context query');st=self.current_source();g=self.observer.body;o=g.owner;before=binding(g);routes={};roster=[];groups={i:[]for i in range(len(self.laws))}
        for j,(req,f)in enumerate(queries):
            ka,kb,target=_keys(req);cell=None
            if target[3]in SCHEMA and SCHEMA[target[3]]==(target[4],target[6]):
                for k in (ka,kb):
                    if k not in routes:routes[k]=route(o,k)
                a,b=routes[ka],routes[kb]
                if a is not None and b is not None and same(a.after,b.before):
                    try:cell=coordinates(a.row,b.row,target,o.roles)
                    except ValueError:cell=None
            matched=tuple(i for i,r in enumerate(self.regions)if cell is not None and r.contains(cell));roster.append((cell,matched))
            # first law additionally carries factual read when no region matches
            for i in matched or(0,):groups[i].append((j,(req,f)))
        raw={};proofs=[]
        for i,rs in groups.items():
            if not rs:continue
            v=json.loads(law_issue(self.observer,self.laws[i],tuple(x[1]for x in rs)));require(v['binding']==before,'cross-cut region proof');raw.update({(i,j):x for (j,_),x in zip(rs,v['results'],strict=True)});proofs.append(dict(region=i,positions=tuple(j for j,_ in rs),request_sha=v['request_sha'],training_scope=v['training_scope']))
        out=[]
        for j,(cell,matched)in enumerate(roster):
            results=tuple((i,raw[i,j])for i in matched or(0,));observed=[x for _,x in results if x['result']['status']=='observed_fact'];candidates=[];chosen=None
            if observed:
                require(all(x==observed[0]for x in observed)and len(observed)==len(results),'observed target proof disagreement');status='observed_fact';chosen=observed[0]
            elif not matched:status='outside_declared_regions' if cell is not None else 'unlocated_prefix'
            elif len(matched)==1:
                i,x=results[0];status=x['result']['status'];chosen=x if status=='hypothesis'else None;candidates=[dict(region=i,status=status,evidence=x)]
            else:
                status='ambiguous_regions' if all(x['result']['status']=='hypothesis'for _,x in results)else 'ambiguous_regions_with_unqualified_candidate'
                candidates=[dict(region=i,status=x['result']['status'],evidence=x)for i,x in results]
            require(all(x['factual']==results[0][1]['factual']for _,x in results),'actual factual source disagreement')
            out.append(dict(status=status,cell=cell,matched_regions=matched,chosen=chosen,candidates=candidates,factual=results[0][1]['factual'],uncertainty=dict(status=status,probability=None),source_authority=False,execution_permitted=False))
        require(self.current_source()==st and binding(g)==before,'changed region registry source cut')
        return encode(dict(type='purple.explicit-overlap-context-registry.v1',binding=before,request_sha=H(encode([(_keys(r),f)for r,f in queries])),regions=tuple(x.clauses for x in self.regions),results=out,components=proofs,source_authority=False,execution_permitted=False))
    def verify(self,prior,queries):
        try:return type(prior)is bytes and prior==self.exchange(queries)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
