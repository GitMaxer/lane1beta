"""Fresh independent owners, matched source operations and combined wire cap."""
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import resource
import numpy as np
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.bound_world import report,read_packet
from ..hkb.compact_batch import FactorCache
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_compact_issued_jan01.adapter import Coordinator
from ..purple_compact_issued_jan01.benchmark import make,route_panel,semantics
from .carrier import CodecPolicy
from .gate import CompactGate

MODES=('raw_plus_compact','sole_compact','sole_compact_smallplan','sole_context_small','sole_flat')
def timed(fn):
    t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
class Arm:
    def __init__(self,mode,seed,n,regime):
        self.mode=mode;self.body,self.states,self.places,self.receipts=make(seed,n,regime);self.seed=seed;self.cache=FactorCache((2 if mode=='sole_context_small' else 8)<<20)if mode!='sole_flat'else None
        self.co=None
        if mode=='raw_plus_compact':
            raw,raw_ms=timed(lambda:Memory.acquire(self.body,('sense',),seed=seed));self.interface,gate_ms=timed(lambda:BodyInterface(raw,self.body))
            self.co,view_ms=timed(lambda:Coordinator(self.interface,seed,n*4096+65536,2**30,('sticky',)))
            self.gate=self.interface.gate;self.build=dict(raw_ms=raw_ms,gate_ms=gate_ms,view_ms=view_ms,total_ms=raw_ms+gate_ms+view_ms)
        else:
            flat=mode=='sole_flat';small=mode in ('sole_compact_smallplan','sole_context_small');locality='direct'if flat else 'context'if mode=='sole_context_small'else 'sticky'
            policy=CodecPolicy(('sense',),seed,'flat'if flat else 'compact',locality,n*4096+65536,1<<20 if small else 8<<20,128<<10 if small else 1<<20)
            self.gate,ms=timed(lambda:CompactGate(self.body,policy,2**30));self.build=dict(total_ms=ms)
    def allocation(self):
        return self.co.views['sticky'].allocation()if self.co else self.gate.allocation()
    def set_cap(self,cap):
        if self.co:self.co.total_budget=cap
        else:self.gate.combined_budget=cap
    def read_batch(self,keys):
        return self.co.views['sticky'].read_batch(keys,self.cache)if self.co else self.gate.issued.read_batch(keys,self.cache)
    def read(self,packet):
        return self.interface.read(packet)if self.co else self.gate.read(packet)
    def propose(self,routes,policy):
        return self.interface.propose(routes,**policy)if self.co else self.gate.propose(routes,cache=self.cache,**policy)
    def ops(self,phase,ids):
        if phase=='revise':
            w=ids[len(ids)//2];state={j:(p[1],p[2],p[0])for j,p in self.states[w].items()}
            return tuple(Write(report('obs-'+w,g,w,state,revision=1,place=self.places[w]),0)for g in ('red','blue'))
        if phase=='revoke':return tuple(Revoke(r)for r in self.receipts[ids[len(ids)//3]])
        if phase=='mask_growth':
            w=ids[-1];state=dict(self.states[w]);j=next(j for j in range(64)if j not in state);state[j]=(.2,.3,.5)
            return tuple(Write(report('obs-'+w,g,w,state,revision=1,place=self.places[w]),0)for g in ('red','blue'))
        if phase=='single_witness':return (Write(report('obs-spare','red','spare',self.states[ids[0]],place=self.places[ids[0]]),None),)
        if phase=='qualify_spare':return (Write(report('obs-spare','blue','spare',self.states[ids[0]],place=self.places[ids[0]]),None),)
        raise ValueError(phase)
    def refresh(self,ops):
        old=self.gate.issued;old_view=self.co.views['sticky']if self.co else None
        if self.co:
            _,write_ms=timed(lambda:self.co.write(ops))
            assert not old.current()and not old_view.current()
            assert self.interface.read(read_packet('duplicate',place=self.places['duplicate'])).geometry['status']=='pending_memory'
            _,resume_ms=timed(self.co.resume);metrics=self.co.last_metrics
            out=dict(source_commit_ms=write_ms,resume_ms=resume_ms,total_ms=write_ms+resume_ms,metrics=metrics,source_checks=self.co.views['sticky']._draft.stats['source_checks'],verified=self.co.views['sticky']._draft.stats['verified'],reused=self.co.views['sticky']._draft.stats['reused'])
        else:
            delta,write_ms=timed(lambda:self.gate.commit(self.gate.prepare(old,ops)))
            assert not old.current()
            assert self.gate.read(read_packet('duplicate',place=self.places['duplicate'])).geometry['status']=='pending_memory'
            new,build_ms=timed(lambda:self.gate.build_candidate(delta));issued,issue_ms=timed(lambda:self.gate.issue(new,delta))
            out=dict(source_commit_ms=write_ms,build_ms=build_ms,issue_ms=issue_ms,resume_ms=build_ms+issue_ms,total_ms=write_ms+build_ms+issue_ms,
                     metrics=dict(issued.metrics),source_checks=new.stats['source_checks'],verified=issued.metrics['verification_fact_reads'],reused=issued.metrics['reused_pages'])
        assert self.gate.issued.current()and not old.current()
        return out

def compare_proposals(a,b):
    assert (a.status,a.selected,len(a.routes))==(b.status,b.selected,len(b.routes))
    worst=0.;eligible=0
    for ar,br in zip(a.routes,b.routes,strict=True):
        assert (ar['status'],ar['candidate'],ar['eligible'])==(br['status'],br['candidate'],br['eligible'])
        assert {r['address']for r in ar['hits']}=={r['address']for r in br['hits']}
        for r in ar['hits']:
            q=next(x for x in br['hits']if x['address']==r['address']);assert (r['pins'],r['proof'],r['coverage'],r['support'])==(q['pins'],q['proof'],q['coverage'],q['support'])
            worst=max(worst,abs(r['distance']-q['distance']))
        eligible+=ar['eligible']
    assert worst<=1e-8
    return worst,eligible

def audit(arms,keys,seed,ids,places):
    ref=arms['raw_plus_compact'];body=ref.body
    truth={}
    for k in keys:
        f=factual(body,_probe(k)).paired
        if f.rows:truth[k]=f
    # True authority/source ledgers must agree across independent owners.
    source=body.dumps();root=seal(ref.gate.issued.root);epoch=ref.gate.issued.epoch
    for a in arms.values():assert a.body.dumps()==source and seal(a.gate.issued.root)==root and a.gate.issued.epoch==epoch
    reference=[]
    panel=route_panel(body,ids,places)
    for route,maxscore in panel:
        policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=maxscore,level_weight=.5)
        reference.append(((route,),policy,ref.propose((route,),policy)))
    if len(panel)>3:
        routes=(panel[0][0],panel[3][0]);policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5)
        reference.append((routes,policy,ref.propose(routes,policy)))
    rows={}
    for mode,a in arms.items():
        positive=negative=0;t=perf_counter()
        for start in range(0,len(keys),16):
            batch=keys[start:start+16];out=a.read_batch(batch)
            for k,(status,f)in zip(batch,out,strict=True):
                if k not in truth:assert f is None;negative+=1
                else:assert status=='recovered'and _same_field(f,truth[k]);positive+=1
        audit_ms=(perf_counter()-t)*1e3;times={}
        for size in (1,4,16):
            rng=np.random.default_rng(seed+size);rs=[]
            for _ in range(8):
                sub=tuple(keys[int(i)]for i in rng.integers(len(keys),size=size))
                out,ms=timed(lambda:a.read_batch(sub));rs.append(ms)
                for k,(status,f)in zip(sub,out,strict=True):
                    assert f is None if k not in truth else status=='recovered'and _same_field(f,truth[k])
            times[str(size)]=median(rs)
        semantic=[]
        for routes,policy,r in reference:
            f,ms=timed(lambda:a.propose(routes,policy));err,eligible=compare_proposals(f,r)
            # P7 derivative independently covers every source competitor,
            # not just the raw reference proposal.
            if a.co:
                for route,rr in zip(routes,r.routes,strict=True):
                    cr=a.co.views['sticky'].candidate_rows(route,a.cache,policy['min_coverage'],policy['level_weight'])
                    assert len(cr)==rr['eligible']and {z['address']for z in cr}=={z['address']for z in rr['hits']}
                    assert semantics(cr,policy)==(rr['status'],rr['candidate'])
                    for z in cr:
                        q=next(x for x in rr['hits']if x['address']==z['address']);assert z['pins']==q['pins']and z['proof']==q['proof'];err=max(err,abs(z['distance']-q['distance']))
                assert err<=1e-8
            semantic.append(dict(status=f.status,eligible=eligible,error=err,proposal_ms=ms))
        # Compare common source-read frames on exact query and uncertain query.
        frames=[]
        for w in (ids[0],ids[len(ids)//3],'spare'):
            place=places[w]if w in places else places[ids[0]]
            for uncertain in (False,True):
                packet=read_packet(w,place=place,uncertain=uncertain);f=a.read(packet);r=ref.read(packet)
                assert f.factual==r.factual and f.uncertainty==r.uncertainty and f.geometry['status']==r.geometry['status'] and f.geometry['proof']==r.geometry['proof']
                assert f.request_sha==r.request_sha and f.epoch==r.epoch and f.source_directory==r.source_directory
                assert f.geometry['levels']==r.geometry['levels']
                assert len(f.geometry['relations'])==len(r.geometry['relations'])
                for (i,p),(j,q)in zip(f.geometry['relations'],r.geometry['relations'],strict=True):assert i==j and np.max(np.abs(np.asarray(p)-q))<=1e-8
                frames.append(f.geometry['status'])
        rows[mode]=dict(positive=positive,negative=negative,audit_ms=audit_ms,read_median_ms=times,semantic=semantic,frames=frames,allocation=a.allocation(),cache=a.cache.accounting()if a.cache else {})
    return rows

def run(seed,n,regime):
    arms={mode:Arm(mode,seed,n,regime)for mode in MODES};ref=arms['raw_plus_compact'];ids=[w for w in ref.states if w!='duplicate'];places=ref.places
    keys=tuple(key(w,places[w])for w in ref.states)+(key('spare',places[ids[0]]),key('spare',('lab','missing',7)))
    cap=max(a.allocation()['combined']for a in arms.values())*5//4+4096
    for a in arms.values():a.set_cap(cap)
    initial={mode:dict(build=a.build,allocation=a.allocation())for mode,a in arms.items()};phases=[]
    for phase in ('initial','revise','revoke','mask_growth','single_witness','qualify_spare'):
        refresh={};old={mode:(a.gate.issued.epoch,a.gate.issued.generation,seal(a.gate.issued.root))for mode,a in arms.items()}
        if phase!='initial':
            for mode,a in arms.items():refresh[mode]=a.refresh(a.ops(phase,ids))
        if phase=='single_witness':
            assert all(a.gate.issued.generation==old[mode][1]and a.gate.issued.epoch>old[mode][0]and seal(a.gate.issued.root)==old[mode][2]for mode,a in arms.items())
        rows=audit(arms,keys,seed+len(phases)*101,ids,places)
        assert all(r['allocation']['combined']<=cap for r in rows.values())
        phases.append(dict(phase=phase,old=old,epochs={mode:a.gate.issued.epoch for mode,a in arms.items()},generations={mode:a.gate.issued.generation for mode,a in arms.items()},source_root=seal(ref.gate.issued.root),refresh=refresh,rows=rows,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(seed,n,phase,[(mode,r['allocation']['combined'],r['positive'],len(r['semantic']),round(r['audit_ms'],2))for mode,r in rows.items()],flush=True)
    return dict(seed=seed,n=n,regime=regime,initial=initial,cap=cap,phases=phases)

if __name__=='__main__':
    out=[];path=Path(__file__).with_name('results.json')
    for seed,n,regime in ((21821,24,'skew'),(21831,48,'mixed'),(21839,72,'skew')):
        out.append(run(seed,n,regime));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
