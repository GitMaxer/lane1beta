"""Locked independent MHEALTH actor-held exact component qualification.

Only acceleration and activity label columns are read. No ECG, gyroscope,
magnetometer, native Flat events or semantic/language claim.
"""
from __future__ import annotations
import argparse,hashlib,json,statistics,time,zipfile
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from .benchmark_multi_screen import CountingBank
from .fixtures import activation,records
from .reading import LocalReadingSession,LocalPhaseChart
from .hybrid_screen import HybridScreenSession
from .multi_screen import MultiScreenSession
from .residual_screen import ResidualScreenSession
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,ROLES

POLICY_SHA='0982e99efd00a7603cc215184320a99a05281515d02884a49b416fd046cbcdbb'
MHEALTH_SHA='16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0'

@dataclass(frozen=True)
class Window:
    actor:int
    activity:int
    start:int
    source_sha:str
    features:np.ndarray
    @property
    def key(self):return f'mhealth:{self.actor:02}:{self.activity:02}:{self.start:06}:{self.source_sha}'

def load_policy():
    p=Path(__file__).with_name('CONSOLIDATION_POLICY.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('independent held policy modified after lock')
    return json.loads(p.read_bytes())

def descriptor(x):
    norm=np.linalg.norm(x,axis=1)
    return np.concatenate([x.mean(0),x.std(0),[norm.mean(),np.abs(np.diff(norm)).mean()]])

def load(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=MHEALTH_SHA:raise ValueError('MHEALTH archive hash mismatch')
    out=[]
    with zipfile.ZipFile(path) as z:
        for actor in range(1,11):
            with z.open(f'MHEALTHDATASET/mHealth_subject{actor}.log') as f:
                # The only columns loaded: ankle, arm, chest acceleration xyz
                # and the provided activity label. ECG/vital channels excluded.
                x=np.loadtxt(f,usecols=(5,6,7,14,15,16,0,1,2,23),dtype=np.float64)
            if not np.isfinite(x).all():raise ValueError('nonfinite acceleration/source label')
            for start in range(0,len(x)-99,100):
                v=x[start:start+100];label=int(v[0,-1])
                if not 1<=label<=12 or not np.all(v[:,-1]==label):continue
                sha=hashlib.sha256(np.ascontiguousarray(v,dtype='<f8').tobytes()).hexdigest()
                out.append(Window(actor,label,start,sha,np.stack([descriptor(v[:,i:i+3])for i in (0,3,6)])))
    return sorted(out,key=lambda r:(r.actor,r.activity,r.start))

def sample(rows,actors,cap,withhold=None):
    out=[];counts={}
    for x in rows:
        key=(x.actor,x.activity)
        if x.actor not in actors or x.activity==withhold or counts.get(key,0)>=cap:continue
        counts[key]=counts.get(key,0)+1;out.append(x)
    return out

def make_source(fit,seed):
    lay=Layout();chart=LocalPhaseChart.gaussian(lay,8,seed+7,bandwidth=np.sqrt(8.));base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32)for d in lay.roles))
    fs=np.stack([r.features for r in fit]);mean=fs.mean(0);sd=np.maximum(fs.std(0),1e-6)
    def encode(row):
        c=base
        for i,role in enumerate(ROLES):c=chart.orient(c,((row.features-mean)/sd)[i],(role,))
        return c
    b=CountingBank(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%b.zones;a=b.plan(c,[float(k==z)for k in range(b.zones)],[0.]*b.zones,[.5]*4,1)
        if not b.acquire(r.key,c,a,Event(c.fingerprint,i+1,z,1,1,.95,True)):raise RuntimeError('source window acquisition refused')
    return b,encode

def plan(bank,c,scope,j):
    if scope=='all':return activation(bank,c)
    return bank.plan(c,[float(i%2==j%2)for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)

def caps(bank,n):
    role=n*(64*4+12);full=n*(bank.layout.width*4+6*12)
    residual=role+n*sum(32*4+20 for _ in range(3))+2*sum(bank.layout.slices[i+3].stop-bank.layout.slices[i+3].start for i in range(3))
    return dict(role=role,full=full,residual=residual)

def setup(bank,first,mode,cap):
    a=activation(bank,first)
    if mode=='direct':return LocalReadingSession(bank),None,None,0,0
    if mode=='full':
        s=MultiScreenSession(bank,max_prepared_bytes=cap['full']);p=s.prepare_C(first,a,storage='fp32',packing='slab')
        return s,p,None,p.logical_bytes,p.build_source_bytes
    if mode=='hybrid':
        s=HybridScreenSession(bank,max_prepared_bytes=cap['role']);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3))
        return s,p,None,sum(x.logical_bytes for x in p),sum(x.build_source_bytes for x in p)
    s=ResidualScreenSession(bank,max_prepared_bytes=cap['residual']);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_residual(first,a,coordinates=32,selection_policy='energy')
    return s,p,r,s.prepared_bytes,sum(x.build_source_bytes for x in p)+r.build_source_bytes

def read(s,p,r,c,a,mode,scope,t):
    if mode=='direct':return s.read(c,a,threshold=t,limit=2),None
    if mode=='hybrid':x=s.read_hybrid_C(p,c,a,threshold=t,limit=2)
    elif mode=='full':x=s.read_screened_C(p,c,a,threshold=t,limit=2)
    else:x=s.read_residual_C(p,r,c,a,threshold=t,limit=2,reuse_query_context=mode=='consolidated' and scope=='alternating',lazy_pair_threshold=mode=='consolidated' and t>=.96)
    return x.receipt,x.stats

def make_metrics():
    return dict(score_cpu=[],score_wall=[],qualify_cpu=[],exact=0,source_payload=0,receipt_hash=0,qualifier_hash=0,local=0,promotion=0,query_gather=0,pair_gather=0,query_interactions=0,query_index=0,score_authority=0,qualifier_authority=0,empty=0,known_queries=0,known_hits=0,known_correct_top1=0,withheld_queries=0,withheld_no_hits=0,claimed_complete=0,certified=0)

def add_metric(m,bank,v,z,elapsed_cpu,elapsed_wall,score_calls,qualify_cpu,qualify_calls,window):
    m['score_cpu'].append(elapsed_cpu);m['score_wall'].append(elapsed_wall);m['qualify_cpu'].append(qualify_cpu);m['exact']+=1;m['score_authority']+=score_calls;m['qualifier_authority']+=qualify_calls
    m['source_payload']+=v.counts.payload_bytes_read;m['receipt_hash']+=v.counts.source_fingerprint_bytes;m['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);m['query_interactions']+=v.counts.query_interactions;m['empty']+=int(not v.hits);m['claimed_complete']+=int(v.complete_threshold_set);m['certified']+=int(v.certified_global_topk)
    if z is not None:
        m['local']+=z.local_matrix_bytes_read;m['promotion']+=z.promotion_bytes_total;m['query_gather']+=getattr(z,'query_gather_bytes',0);m['pair_gather']+=getattr(z,'prepared_pair_gather_bytes',0);m['query_index']+=getattr(z,'query_index_bytes',0)
    if window.activity==12:m['withheld_queries']+=1;m['withheld_no_hits']+=int(not v.hits)
    else:
        m['known_queries']+=1;m['known_hits']+=int(bool(v.hits))
        if v.hits:m['known_correct_top1']+=int(int(v.hits[0].page.key.split(':')[2])==window.activity)

def finalize(m,setup_ms):
    for k in ('score_cpu','score_wall','qualify_cpu'):
        m['median_'+k+'_ms']=statistics.median(m[k]);m['mean_'+k+'_ms']=statistics.mean(m.pop(k))
    m['logical_score_byte_proxy']=m['source_payload']+m['local']+2*m['promotion']+m['query_gather']+m['pair_gather']
    m['one_off_score_and_setup_ms']=setup_ms+m['median_score_wall_ms']
    return m

def qualification_split(rows,split,policy):
    seed=split['seed'];fit=sample(rows,set(split['fit']),16,withhold=12);cal=sample(rows,set(split['cal']),6);held=sample(rows,set(split['held']),6)
    assert not(set(split['fit'])&set(split['cal']) or set(split['fit'])&set(split['held']) or set(split['cal'])&set(split['held']))
    bank,encode=make_source(fit,seed);pin=bank.fingerprint();cap=caps(bank,len(fit));first=encode(fit[0]);sets={'CAL':[(x,encode(x))for x in cal],'HELD':[(x,encode(x))for x in held]};out={};truth={};complete_truth={};stock_checks=0
    for mode in ('direct','hybrid','full','residual'):
        before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s,p,r,retained,build=setup(bank,first,mode,cap);setup_cpu=(time.process_time_ns()-ct)/1e6;setup_ms=(time.perf_counter_ns()-st)/1e6
        arm_names=('residual','consolidated')if mode=='residual' else(mode,)
        arms={name:dict(retained=retained,build_source=build,setup_ms=setup_ms,setup_cpu_ms=setup_cpu,setup_authority=bank.calls-before,partitions={})for name in arm_names}
        for part,windows in sets.items():
            for scope in ('all','alternating'):
                for t in policy['evaluation']['thresholds']:
                    ms={name:make_metrics()for name in arm_names}
                    for j,(w,c)in enumerate(windows):
                        a=plan(bank,c,scope,j);key=(part,scope,t,j)
                        names=arm_names if j%2 else tuple(reversed(arm_names))
                        for name in names:
                            m=ms[name];before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();v,z=read(s,p,r,c,a,name,scope,t);cpu=(time.process_time_ns()-ct)/1e6;wall=(time.perf_counter_ns()-st)/1e6;score_calls=bank.calls-before
                            before=bank.calls;ct=time.process_time_ns();s.qualify_result(v,activation=a);qcpu=(time.process_time_ns()-ct)/1e6;qc=bank.calls-before
                            rec=records(v)
                            if mode=='direct':
                                truth[key]=rec
                                # Independent stock native source scoring and
                                # exact complete-threshold oracle on a locked
                                # sparse subset (not used for tuning).
                                if part=='HELD' and j%24==0 and t in (.2,.96):
                                    native,_=bank.recall(c,a,limit=2,threshold=t);assert tuple((h.page.key,h.fields,h.interactions,h.score,h.weight)for h in native)==tuple((h.page.key,h.fields,h.interactions,h.score,h.zap_weight)for h in v.hits);stock_checks+=1
                                    exhaustive=s.read(c,a,threshold=t,limit=None);s.qualify_result(exhaustive,activation=a);complete_truth[key]=records(exhaustive)
                            else:assert rec==truth[key],(seed,name,key)
                            if v.complete_threshold_set and key in complete_truth:assert rec==complete_truth[key]
                            add_metric(m,bank,v,z,cpu,wall,score_calls,qcpu,qc,w)
                    for name,m in ms.items():arms[name]['partitions'].setdefault(part,{})[scope+'/'+str(t)]=finalize(m,setup_ms)
        out.update(arms);del s,p,r,v,z
    assert bank.fingerprint()==pin
    revision=revision_control(bank,fit,encode,cap,seed)
    return dict(seed=seed,actors=split,fit_windows=len(fit),cal_windows=len(cal),held_windows=len(held),fit_withheld_activity=12,cal_withheld_windows=sum(x.activity==12 for x in cal),held_withheld_windows=sum(x.activity==12 for x in held),caps=cap,bank_unchanged_during_benchmark=True,exact_stock_sample_checks=stock_checks,source_revision=revision,models=out)

def revision_control(bank,fit,encode,cap,seed):
    target=fit[0];donor=next(x for x in fit[1:]if (x.actor,x.activity)==(target.actor,target.activity));old=next(p for p in bank.pages if p.key==target.key);old_fields=old.code.fields;code=old.code.replace('object',encode(donor).fields[0]);assert not np.array_equal(old.code.fields[0],code.fields[0])
    before_pages={p.key:(p,p.fingerprint)for p in bank.pages};s,p,r,_,_=setup(bank,old.code,'residual',cap);a=activation(bank,old.code);oldreceipt,_=read(s,p,r,old.code,a,'consolidated','all',.2);s.qualify_result(oldreceipt,activation=a)
    foreign=LocalReadingSession(bank);refusals=0
    try:foreign.qualify_result(oldreceipt,activation=a)
    except ValueError:refusals+=1
    else:raise AssertionError('foreign receipt accepted')
    actual=bank.plan(code,[float(k==old.zone)for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,1)
    assert bank.acquire(old.key,code,actual,Event(code.fingerprint,len(fit)+100,old.zone,1,1,.95,True),expected_revision=old.revision,role='object')
    try:s.qualify_result(oldreceipt,activation=a)
    except ValueError:refusals+=1
    else:raise AssertionError('stale receipt accepted')
    a2=activation(bank,code)
    try:s.read_residual_C(p,r,code,a2,reuse_query_context=True,lazy_pair_threshold=True)
    except ValueError:refusals+=1
    else:raise AssertionError('stale view accepted')
    new=next(p for p in bank.pages if p.key==target.key);assert new.revision==old.revision+1
    assert np.array_equal(new.code.fields[1],old_fields[1]) and np.array_equal(new.code.fields[2],old_fields[2])
    protected=sum(p.key!=target.key and p is before_pages[p.key][0] and p.fingerprint==before_pages[p.key][1] for p in bank.pages);assert protected==len(fit)-1
    direct=LocalReadingSession(bank);a2=activation(bank,code);v=direct.read(code,a2,threshold=-1,limit=None);direct.qualify_result(v,activation=a2);truth=records(v)
    # Exact current top2 on new prepared owners, incl changed source relation.
    check=0
    for mode in ('hybrid','full','residual','consolidated'):
        ss,pp,rr,_,_=setup(bank,code,'residual'if mode=='consolidated'else mode,cap)
        for t in (.2,.96):
            a2=activation(bank,code);x,_=read(ss,pp,rr,code,a2,mode,'all',t);ss.qualify_result(x,activation=a2);d=direct.read(code,a2,threshold=t,limit=2);assert records(x)==records(d);check+=1
    target_row=next(h for h in v.hits if h.page.key==target.key);assert target_row.page.revision==new.revision and target_row.page_sha==new.fingerprint
    return dict(seed=seed,source_key=target.key,donor_key=donor.key,old_revision=old.revision,new_revision=new.revision,old_sha=old.fingerprint,new_sha=new.fingerprint,unrelated_pages_identical=protected,old_or_foreign_refusals=refusals,new_exact_reads=check)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    policy=load_policy();rows=load(a.mhealth)
    result=dict(policy_sha=POLICY_SHA,source_sha=MHEALTH_SHA,doi=policy['archive']['doi'],valid_uniform_windows=len(rows),policy=policy,panels=[])
    for split in policy['splits']:
        result['panels'].append(qualification_split(rows,split,policy));a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
