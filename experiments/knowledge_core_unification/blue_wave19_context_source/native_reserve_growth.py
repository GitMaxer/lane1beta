"""Wave19C6 — actual append-only source geometry on a frozen learned owner.

Train only source-frame coordinates witnessed in the 18 native TRAIN cues.
Then acquire missing source residual directions from independent actual HKB
source observations (not native answer tokens), without native W writes.
Old E/mean/radius/anchor stay exact. Compare initial fail-closed, exact
expanded reserve, projected-only source geometry, and reserve orientation
sham. The sham preserves all source-vector Gram geometry and old directions;
native tangent whole-Gram is not assumed. No new downstream row claimed.
"""
import argparse,json,random,time,math
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,scoped as source_scope,req,data_sha256,
    GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .native_context import construct,SEEDS
from .fixture import source_fixture
from .learned_lexicon import LearnedCodes
from .authority import issued
from . import reserved_frame as reserve
from . import spherical_frame as sphere

class SourceIndex(LearnedCodes):
    def __init__(self,*args,index,authority,mode,**kw):
        super().__init__(*args,**kw);req(issued(authority),'issued source geometry')
        self.index=tuple((tuple(k),tuple(map(float,v)))for k,v in sorted(index.items()));self.authority=authority;self.mode=mode
        self.index_sha=sha256(json.dumps(self.index,separators=(',',':')).encode()).hexdigest()
    def entry(self,k):return next((v for a,v in self.index if a==k),None)
    def visible(self,p):
        v=super().visible(p)
        if v is None or not issued(self.authority)or self.entry(v[0])is None:return None
        return v
    def __getitem__(self,p):
        v=self.visible(p);req(v is not None,'current observed bounded source frame')
        k,sp=v;z=np.asarray(self.entry(k),float);req(abs(np.linalg.norm(z)-1)<1e-8,'unit carrier')
        self.receipts.append(dict(visible=k,spans=sp,source_index=self.index_sha,mode=self.mode,frame=self.authority.digest()))
        return z,z

def source_indices(seed,source,visible):
    initial=reserve.fit(source,visible,seed)
    # The canonical source snapshot is deterministic. Read actual independently
    # co-witnessed facts from its source FIT cohort, not native HELD labels.
    owner,C,_,_=source_fixture(seed+17000);req(owner.digest()==source.owner.digest(),'exact current source snapshot')
    # Acquisition is executed later after native A is trained; only prepare initial.
    idx={}
    for v in visible:
        s,z=reserve.initial_encode(source,initial,v);req(s=='encoded','observed source FIT frame');idx[v]=z
    return initial,idx,C

def growth_indices(seed,source,initial,initial_idx,C):
    grown=reserve.acquire(source,initial,tuple(c[0]for c in C),seed)
    E=np.concatenate([np.asarray(b.embedding)for b in initial.base.frame.blocks]+[np.asarray(initial.base.radii).T,np.asarray(initial.radial)[:,None]],axis=1)
    U,_,_=np.linalg.svd(E,full_matrices=True);fixed=U[:,:E.shape[1]];other=U[:,E.shape[1]:]
    Q=np.linalg.qr(np.random.default_rng(seed+601).normal(size=(other.shape[1],other.shape[1])))[0]
    R=fixed@fixed.T+other@Q@other.T;req(np.max(abs(R@E-E))<1e-10,'old subspace fixed in reserve sham')
    expanded={};projected={};sham={}
    for c in range(3):
        for x in range(3):
            for y in range(3):
                v=(x,y,c);s,z=reserve.encode(source,grown,v)
                if z is None:continue
                if v in initial_idx:
                    req(np.array_equal(z,initial_idx[v]),'old actual source 64D byte invariance')
                    expanded[v]=z;projected[v]=z;sham[v]=z
                else:
                    status,p,_,_=sphere.encode(source,initial.base,v);req(status=='encoded','bounded projected source diagnostic')
                    p=math.sqrt(1-initial.energy)*p+math.sqrt(initial.energy)*np.asarray(initial.radial)
                    expanded[v]=z;projected[v]=p;sham[v]=R@z
    req(set(initial_idx)<=set(expanded),'all old source coordinates retained')
    a=np.stack([expanded[k]for k in sorted(expanded)]);b=np.stack([sham[k]for k in sorted(expanded)])
    gram=float(np.max(abs(a@a.T-b@b.T)));req(gram<1e-9,'whole source-frame Gram sham')
    return grown,expanded,projected,sham,gram

def run(seed,assets,out):
    req(seed in SEEDS,'predeclared contextual reserve seed');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,codes,_,prov,source=construct(seed,assets);visible=tuple(tuple(r['visible'])for r in rows if r['split']=='train');initial,idx,C=source_indices(seed,source,visible)
    mk=lambda index,authority,mode:SourceIndex(source,codes.compiler,codes.enc,codes.dec,codes.basis,index=index,authority=authority,mode=mode)
    initial_codes=mk(idx,initial,'initial')
    cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,cases=rows,source=prov,initial_source_frame=initial.digest(),initial_source_count=len(idx),arms={},scope='native_frozen_W_source_reserve_expansion',candidate_only=True)
    begun=time.monotonic()
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);snap=core.export_runtime_state();result['pristine']=data_sha256(snap)
        for r in rows:
            t=core.encode_text(r['answer']);q=core.encode_text(r['prompt']);req(len(t)==1 and t[0]not in q and q==codes.enc(r['prompt']),'hidden teacher exact BPE')
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows];training=[r for r in rows if r['split']=='train'];req(len(training)==18,'18 observed source cues')
        phase=[];records=[];weights=[]
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,initial_codes,'bound',None,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                records.clear();tick=int(core.chemistry.tick)
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500);schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue19-observed-context-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                    result.update(status='training',pre=pre,train_ticks=int(core.chemistry.tick)-tick,weights=weights,train_records=records);save()
            trained=data_sha256(core.export_runtime_state());result['trained_pin']=trained
            # Only after native acquisition finishes: append observed source
            # residual structure; no neural credit or native bank mutation.
            g,expanded,projected,sham,gram=growth_indices(seed,source,initial,idx,C)
            result.update(expanded_source_frame=g.digest(),expanded_source_count=len(expanded),new_source_count=len(expanded)-len(idx),source_gram_error=gram,source_growth={x.name:len(x.basis[0])for x in g.grown});save()
            arm_codes={'initial':initial_codes,'expanded':mk(expanded,g,'expanded'),'projected_only':mk(projected,g,'projected_only'),'reserve_sham':mk(sham,g,'reserve_sham')}
            for mode,cc in arm_codes.items():
                rec=[]
                with source_scope(core,cc,'bound',None,rec):
                    post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==trained,'exact full learned native owner frozen')
                result['arms'][mode]=dict(post=post,transport=rec);result.update(status='evaluation',phase_records=phase);save()
        base=result['arms']['initial']['post']['rows']
        result['known_exact_parity']={mode:sum(data_sha256(a)==data_sha256(b)for a,b in zip(base,v['post']['rows'])if a['family_id']!='newpair')for mode,v in result['arms'].items()}
        result.update(status='complete',total_actual_ticks=result['train_ticks']+pre['physical_ticks']+sum(a['post']['physical_ticks']for a in result['arms'].values()),wall_seconds=time.monotonic()-begun,compiler_receipts={k:v.receipts for k,v in arm_codes.items()});save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
