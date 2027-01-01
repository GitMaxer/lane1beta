"""Actual query/read end-to-end under complete source issuance and local updates."""
from pathlib import Path
from time import perf_counter
import json,sys,resource
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.contract import Query
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_shared_basis_jan01.gate import SharedGate
from ..purple_integer_residual_jan01.fast_gate import FastIntegerGate
from .world import make,operations,panel,read_panel
from .interface import Adapter
from .query import proposal_batch
MODES=('stock_flat','stock_hkb','flat_lattice','geo_lattice','integer_fast')
DEV=((24101,24,'correlated',12),)
HELD=((24111,48,'repeated',24),(24113,48,'correlated',24),(24117,48,'unstructured',24),(24119,96,'correlated',48))
P=Path(__file__).parent
class Arm:
    def __init__(self,mode,seed,n,regime,cs):
        self.mode=mode;self.body,self.f,self.p,self.r=make(seed,n,regime,cs);self.cache=None;t=perf_counter()
        if mode.startswith('stock'):
            flat=mode=='stock_flat';p=CodecPolicy(('sense',),seed,'flat'if flat else'compact','direct'if flat else'context',n*8192+65536,0 if flat else 256<<10,0 if flat else 128<<10)
            self.g=CompactGate(self.body,p,1<<30);self.cache=None if flat else WalshCache((2<<20)-(384<<10)-(64<<10),0,32<<20,backend='numpy')
        else:
            p=Policy(('sense',),seed,'flat'if mode=='flat_lattice'else'geo',True,lattice_bits=40)
            self.g=FastIntegerGate(self.body,p,1<<30,(512-64)<<10,96<<10)if mode=='integer_fast'else SharedGate(self.body,p,1<<30,(2<<20)-(64<<10))
        self.build_ms=(perf_counter()-t)*1e3;self.all=Adapter(self.g,self.cache,selective=False);self.sel=Adapter(self.g,self.cache,selective=True)
        self.audit=self.sel.refresh()
    def allocation(self):
        a=self.g.allocation();return a|dict(cache=self.cache.accounting()if self.cache else a.get('cache',{}),certificate=self.sel.accounting(),heap=retained(self.g,self.cache,self.sel,self.all))
    def update(self,ops):
        old=self.g.issued;prior_ids={id(p)for p in old.pages};t=perf_counter();d=self.g.commit(self.g.prepare(old,ops));t1=perf_counter();assert not old.current()
        c=self.g.build_candidate(d);t2=perf_counter();new=self.g.issue(c,d);t3=perf_counter();assert new.current()
        r=self.sel.refresh();t4=perf_counter()
        return dict(total_ms=(t3-t)*1e3,certified_total_ms=(t4-t)*1e3,commit_ms=(t1-t)*1e3,build_ms=(t2-t1)*1e3,issue_ms=(t3-t2)*1e3,certificate=r,old_epoch=old.epoch,epoch=new.epoch,old_generation=old.generation,generation=new.generation,old_source=old.source_seal,source=new.source_seal,retained_pages=sum(id(p)in prior_ids for p in new.pages),metrics=dict(new.metrics))
def compare(a,b,same=True):
    assert (a.status,a.selected,len(a.routes))==(b.status,b.selected,len(b.routes)),(a.status,b.status,a.selected,b.selected)
    if same:assert a==b
    worst=0.;ties=0
    for x,y in zip(a.routes,b.routes,strict=True):
        assert (x['status'],x['candidate'],x['eligible'])==(y['status'],y['candidate'],y['eligible'])
        aa={z['address']:z for z in x['hits']};bb={z['address']:z for z in y['hits']}
        if aa.keys()!=bb.keys():
            # Different source-equivalent codecs can round an exact tie
            # differently at the displayed top-k boundary. No selected
            # candidate can be changed; validate score-equivalent boundary.
            assert x['status'] in ('ambiguous','numerical_abstain','distance_abstain') or x['candidate']==y['candidate']
            for k in aa.keys()-bb.keys():assert any(abs(aa[k]['distance']-bb[j]['distance'])<1e-8 for j in bb.keys()-aa.keys())
            ties+=1
        for k in aa.keys()&bb.keys():
            v,w=aa[k],bb[k];assert(v['pins'],v['proof'],v['coverage'],v['support'])==(w['pins'],w['proof'],w['coverage'],w['support'])
            worst=max(worst,abs(v['distance']-w['distance']))
    assert worst<1e-8
    return worst,ties
def run(seed,n,regime,cs):
    arms={m:Arm(m,seed,n,regime,cs)for m in MODES};ref=arms['flat_lattice'];cap=max(a.g.allocation()['combined']for a in arms.values())*3//2+8192
    for a in arms.values():a.g.combined_budget=cap
    initial={m:dict(build_ms=a.build_ms,certificate=a.audit,allocation=a.allocation())for m,a in arms.items()};phases=[];rng=np.random.default_rng(seed+97);prior={}
    for idx,(name,op)in enumerate([('initial',None)]+operations(ref.f,ref.p,ref.r)):
        updates={}
        if op:
            for m in MODES:
                a=arms[m];old=a.g.issued;updates[m]=a.update(op)
                oldout=proposal_batch(old,(prior[m][0],),a.cache)
                assert oldout.frames[0].status=='stale_or_pending'
                assert not a.sel.verify_proposal(prior[m][1],prior[m][0].routes,top_k=prior[m][0].top_k,max_pages=prior[m][0].max_pages,min_coverage=prior[m][0].min_coverage,min_margin=prior[m][0].min_margin,max_score=prior[m][0].max_score,level_weight=prior[m][0].level_weight)
                assert not a.sel.verify_read(prior[m][2],prior[m][3])
        source=ref.body.dumps();root=ref.g.issued.source_seal;epoch=ref.g.issued.epoch
        assert all(a.body.dumps()==source and a.g.issued.source_seal==root and a.g.issued.epoch==epoch and a.g.issued.current()and a.g.allocation()['combined']<=cap for a in arms.values())
        # Cue input derives from original observations, not current answer;
        # after revision/revoke some cues are legitimately outdated.
        batches=panel(ref.f,ref.p,seed+idx*121,6);reads=read_panel(ref.f,ref.p,seed+idx*121);outputs={};stats={}
        for m in rng.permutation(MODES):
            a=arms[m];stats[m]=dict(all=[],selective=[],serial=[]);outputs[m]=[]
            for j,batch in enumerate(batches):
                funcs=(('all',a.all),('selective',a.sel))if j%2==0 else(('selective',a.sel),('all',a.all));frames={}
                for label,h in funcs:
                    t=perf_counter();out=h.propose_batch(batch);wall=(perf_counter()-t)*1e3
                    assert all(x.status not in ('interference','stale_or_pending') for x in out.frames)
                    stats[m][label].append(out.stats|dict(wall_ms=wall));frames[label]=out.frames
                for x,y in zip(frames['all'],frames['selective'],strict=True):compare(x,y)
                outputs[m].extend(frames['selective'])
                if j==0:
                    t=perf_counter();serial=[a.all.propose_batch((q,))for q in batch];wall=(perf_counter()-t)*1e3
                    assert tuple(z.frames[0]for z in serial)==frames['all']
                    stats[m]['serial'].append(dict(wall_ms=wall,decoded_pages=sum(z.stats['decoded_pages']for z in serial),source_fact_reads=sum(z.stats['source_fact_reads']for z in serial),eligible_scores=sum(z.stats['eligible_scores']for z in serial)))
            t=perf_counter();ra,sa=a.all.read_packets(reads);wa=(perf_counter()-t)*1e3;t=perf_counter();rb,sb=a.sel.read_packets(reads);wb=(perf_counter()-t)*1e3;assert ra==rb
            assert all(a.sel.verify_read(x,p)for x,p in zip(rb[:2],reads[:2],strict=True))
            prior[m]=(batches[0][0],outputs[m][0],rb[0],reads[0])
            assert a.sel.verify_proposal(outputs[m][0],batches[0][0].routes,top_k=batches[0][0].top_k,max_pages=batches[0][0].max_pages,min_coverage=batches[0][0].min_coverage,min_margin=batches[0][0].min_margin,max_score=batches[0][0].max_score,level_weight=batches[0][0].level_weight)
            if m.startswith('stock'):
                # Existing independent stock public read/propose paths.
                ex=a.g.read(reads[0]);assert ex.factual==rb[0].factual and ex.geometry['status']==rb[0].geometry['status']
                q=batches[0][0];kw=dict(top_k=q.top_k,max_pages=q.max_pages,min_coverage=q.min_coverage,min_margin=q.min_margin,max_score=q.max_score,level_weight=q.level_weight)
                s=WalshSession(a.g.issued,a.cache).propose(q.routes,**kw)if a.cache else a.g.propose(q.routes,**kw);compare(s,outputs[m][0],False)
            stats[m]['read']=dict(all=sa|dict(wall_ms=wa),selective=sb|dict(wall_ms=wb),verified=2,recovered=sum(z.geometry['status']=='recovered'for z in rb),missing=sum(z.geometry['status']=='missing'for z in rb))
            stats[m]['allocation']=a.allocation()
        numerical={}
        for m in MODES:
            e=0.;tie=0
            for x,y in zip(outputs[m],outputs['flat_lattice'],strict=True):
                # Page budget can differ by layout; compare common
                # nonbudget outcomes and count honest budget differences.
                if x.status=='budget'or y.status=='budget':continue
                q,t=compare(x,y,False);e=max(e,q);tie+=t
            numerical[m]=dict(max_distance_error=e,display_ties=tie,budget=sum(z.status=='budget'for z in outputs[m]))
        phases.append(dict(phase=name,epoch=epoch,source=root,updates=updates,stats=stats,numerical=numerical,statuses={m:{s:sum(z.status==s for z in outputs[m])for s in sorted({z.status for z in outputs[m]})}for m in MODES}))
        print(seed,name,[(m,round(sum(z['wall_ms']for z in stats[m]['all']),1),round(sum(z['wall_ms']for z in stats[m]['selective']),1),sum(z['source_fact_reads']for z in stats[m]['all']),sum(z['source_fact_reads']for z in stats[m]['selective']))for m in MODES],flush=True)
    return dict(seed=seed,n=n,regime=regime,context_size=cs,cap=cap,initial=initial,phases=phases,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='dev':x=run(*DEV[0]);f='dev.json'
    else:x=run(*HELD[int(arg)]);f='held_'+str(x['seed'])+'.json'
    (P/f).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
