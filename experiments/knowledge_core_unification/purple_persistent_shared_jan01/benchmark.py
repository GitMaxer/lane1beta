"""Actual persistent source authority vs legacy source/shared and common stock.
All independent controls have identical source receipts and no duplicate raw M.
"""
from pathlib import Path
from time import perf_counter
import json,sys,resource
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.contract import Query
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap as atlas_bootstrap
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_concrete_shared_body_jan01.body import ConcreteBody
from ..purple_integer_issued_query_jan01.world import make,operations,panel,read_panel
from ..purple_integer_issued_query_jan01.benchmark import compare
from ..purple_compact_sole_jan01.heap_probe import retained
from .body import Body
from .interface import Adapter
from .checkpoint import export,restore,h
MODES=('legacy_flat','legacy_integer','persistent_stock_flat','persistent_stock_hkb','persistent_flat','persistent_integer')
DEV=((24501,24,'correlated',12),)
HELD=((24511,48,'repeated',24),(24513,48,'correlated',24),(24517,48,'unstructured',24),(24519,96,'correlated',48))
P=Path(__file__).parent
class Arm:
    def __init__(self,mode,seed,n,regime,cs):
        self.mode=mode;self.owner,self.f,self.p,self.r=make(seed,n,regime,cs);self.cache=None;t=perf_counter()
        if mode.startswith('legacy'):
            self.body=ConcreteBody.open(self.owner,Policy(('sense',),seed,'geo'if mode.endswith('integer')else'flat',True,lattice_bits=40),1<<20);self.g=self.body.gate
        elif mode.startswith('persistent_stock'):
            flat=mode.endswith('flat');PersistentAtlas.attach(self.owner);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,'flat'if flat else'compact','direct'if flat else'context',n*8192+65536,0 if flat else 256<<10,0 if flat else 128<<10),1<<20);self.cache=None if flat else WalshCache((2<<20)-(384<<10)-(64<<10),0,32<<20,backend='numpy');self.body=Adapter(self.g,self.cache,selective=True)
        else:
            self.body=Body.open(self.owner,Policy(('sense',),seed,'geo'if mode.endswith('integer')else'flat',True,lattice_bits=40),1<<20,share_metadata=True);self.g=self.body.gate
        self.build_ms=(perf_counter()-t)*1e3
    def update(self,ops):
        old=self.g.issued;prior_atlas=self.owner._atlas._state if isinstance(self.owner._atlas,PersistentAtlas)else None;before=len(self.owner._journal);t=perf_counter()
        res=self.g.write(ops)if self.mode.startswith('persistent_stock')else self.body.write(ops)
        ms=(perf_counter()-t)*1e3;assert res.status=='source_and_memory_current'and not old.current()
        d=getattr(self.g,'transition',None);transition=None
        if d is not None:
            assert d.current()and d.prior_state_id==id(prior_atlas)and d.prior_journal_len==before and d.current_journal_len==len(self.owner._journal)
            transition=dict(writes=d.writes,events=len(d.events),prior_epoch=d.prior_epoch,current_epoch=d.current_epoch,journal_digest=d.journal_digest,prior_root=d.prior_root.hex(),current_root=d.current_root.hex())
        return dict(ms=ms,journal_appended=len(self.owner._journal)-before,metrics=dict(self.g.issued.metrics),transition=transition,closure=getattr(self.body,'last_closure',None),certificate=getattr(self.body,'last_audit',None))
    def allocation(self):
        return self.g.allocation()|dict(cache=self.cache.accounting()if self.cache else getattr(self.g,'cache',None).accounting()if hasattr(self.g,'cache')else{},heap=retained(self.g,self.body,self.cache),atlas_root=self.owner._atlas._state.seal.hex()if isinstance(self.owner._atlas,PersistentAtlas)else None)
def run(seed,n,regime,cs):
    arms={m:Arm(m,seed,n,regime,cs)for m in MODES};ref=arms['legacy_flat'];phases=[];rng=np.random.default_rng(seed+99)
    initial={m:dict(build_ms=a.build_ms,allocation=a.allocation())for m,a in arms.items()}
    for idx,(name,op)in enumerate([('initial',None)]+operations(ref.f,ref.p,ref.r)):
        updates={}
        if op:
            for m in MODES:updates[m]=arms[m].update(op)
        source=ref.owner.dumps();root=ref.g.issued.source_seal;epoch=ref.g.issued.epoch
        assert all(a.owner.dumps()==source and a.g.issued.source_seal==root and a.g.issued.epoch==epoch and a.g.issued.current()for a in arms.values())
        roots={a.owner._atlas._state.seal for m,a in arms.items()if m.startswith('persistent')};assert len(roots)==1
        if op:
            ds=[updates[m]['transition']for m in MODES if m.startswith('persistent')];assert all(d==ds[0]for d in ds) and all(updates[m]['journal_appended']==ds[0]['writes']for m in MODES)
        pr={};rd={};stats={}
        qs=panel(ref.f,ref.p,seed+idx*121,2);packets=read_panel(ref.f,ref.p,seed+idx*121,8)
        for m in rng.permutation(MODES):
            a=arms[m];t=perf_counter();frames=[];qstats=[]
            for b in qs:
                x=a.body.propose_batch(b);frames.extend(x.frames);qstats.append(x.stats)
                assert all(z.status not in ('interference','stale_or_pending')for z in x.frames)
            qms=(perf_counter()-t)*1e3;t=perf_counter();reads,rs=a.body.read_packets(packets);rms=(perf_counter()-t)*1e3
            # Actual complete source field audit of current issued carrier.
            ks=tuple(key(w,a.p[w])for w in a.f)+(key('spare',a.p[list(a.f)[3]]),);pos=neg=0
            t=perf_counter()
            for i in range(0,len(ks),16):
                batch=ks[i:i+16]
                if a.cache:
                    from ..purple_compact_walsh_jan01.session import WalshSession
                    # Exact stock persistent gate is deliberately not allowed
                    # by WalshSession legacy type. Full direct issued read
                    # remains authoritative; public query uses our explicit whitelist.
                    found=a.g.issued.read_batch(batch)
                else:found=a.g.issued.read_batch(batch)
                for k,(s,f)in zip(batch,found,strict=True):
                    truth=factual(a.owner,_probe(k)).paired
                    if truth.rows:assert s=='recovered'and _same_field(f,truth);pos+=1
                    else:assert f is None;neg+=1
            audit_ms=(perf_counter()-t)*1e3
            pr[m]=frames;rd[m]=reads;stats[m]=dict(query_ms=qms,read_ms=rms,source_audit_ms=audit_ms,positive=pos,negative=neg,query_source_reads=sum(z['source_fact_reads']for z in qstats),eligible=sum(z['eligible_scores']for z in qstats),hidden=sum(z['hidden']for z in qstats),read_source_reads=rs['source_fact_reads'],allocation=a.allocation())
        for m in MODES:
            for a,b in zip(pr[m],pr['legacy_flat'],strict=True):
                if a.status=='budget'or b.status=='budget':continue
                compare(a,b,False)
            for a,b in zip(rd[m],rd['legacy_flat'],strict=True):
                assert a.factual==b.factual and a.geometry['status']==b.geometry['status'] and a.uncertainty==b.uncertainty
        # Identical shared M layout/canonical payload across stock/persistent
        # source authority; descriptor root encoding unchanged.
        assert arms['legacy_flat'].g.issued.generation==arms['persistent_flat'].g.issued.generation
        assert arms['legacy_integer'].g.issued.generation==arms['persistent_integer'].g.issued.generation
        checkpoints={}
        if idx in (0,2,8):
            for m in ('persistent_flat','persistent_integer'):
                a=arms[m];t=perf_counter();raw=export(a.body);z=restore(raw,h(raw));ms=(perf_counter()-t)*1e3
                assert z.state()==a.body.state()and z.owner.dumps()==a.owner.dumps()and z.gate.issued.memory.wire()==a.g.issued.memory.wire()and z.gate.transition is None and z.closure.current()
                checkpoints[m]=dict(bytes=len(raw),ms=ms,atlas_root=z.state()['atlas_root'])
        phases.append(dict(phase=name,epoch=epoch,source=root,updates=updates,stats=stats,checkpoints=checkpoints))
        print(seed,name,[(m,round(stats[m]['query_ms'],1),round(updates.get(m,{}).get('ms',0),1),stats[m]['allocation']['heap']['model_bytes'])for m in MODES],flush=True)
    return dict(seed=seed,n=n,regime=regime,context_size=cs,cap=1<<20,initial=initial,phases=phases,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='dev':x=run(*DEV[0]);f='dev.json'
    else:x=run(*HELD[int(arg)]);f='held_'+str(x['seed'])+'.json'
    (P/f).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
