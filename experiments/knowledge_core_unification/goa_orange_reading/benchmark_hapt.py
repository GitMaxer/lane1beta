"""Independent participant-held real HAPT observations through the detached GOA reader.

UCI HAPT source: https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions
The labels are used only for evaluation/split exclusion/calibration, never
as role-vector features or source keys. Synthetic native bank Event records
are component fixtures, not authenticated spikes. No natural language proof.
"""
from __future__ import annotations
import argparse,hashlib,io,json,statistics,time,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from .reading import LocalPhaseChart,LocalReadingSession
from .fixtures import records
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES

HAPT_SHA='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'


def load(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=HAPT_SHA:raise ValueError('HAPT archive mismatch')
    out=[];cache={}
    with zipfile.ZipFile(path) as z:
        labels=np.loadtxt(io.BytesIO(z.read('RawData/labels.txt')),dtype=int)
        for exp,u,act,lo,hi in labels:
            if not 7<=act<=12:continue
            if (exp,u) not in cache:
                stem=f'exp{exp:02}_user{u:02}.txt'
                cache[exp,u]=tuple(np.loadtxt(io.BytesIO(z.read('RawData/'+channel+'_'+stem))) for channel in ('acc','gyro'))
            acc,gyro=cache[exp,u];a=acc[lo-1:hi];g=gyro[lo-1:hi]
            if len(a)<20 or len(g)!=len(a) or not np.isfinite(a).all() or not np.isfinite(g).all():continue
            w=max(4,len(a)//5)
            def phase(v):
                n=np.linalg.norm(v,axis=1)
                return np.r_[v.mean(0),v.std(0),n.mean(),n.std()]
            x=np.stack((phase(a[:w]),np.r_[a[-w:].mean(0)-a[:w].mean(0),g.sum(0)/50.,
                                           np.sqrt(np.mean(g*g)),len(a)/50.],phase(a[-w:])))
            # Exact source window identity without activity label.
            k=f'hapt:exp{exp:02}:user{u:02}:{lo}-{hi}'
            out.append((k,int(u),int(act),x))
    if len(set(r[0] for r in out))!=len(out):raise ValueError('duplicate observed windows')
    return out


def calibrated_threshold(scores,pred,truth,unknown):
    # Balanced correct admission vs unknown refusal on CAL participants ONLY.
    # A wrong class prediction is not a correct known admission.
    scores=np.asarray(scores);pred=np.asarray(pred);truth=np.asarray(truth)
    known=truth!=unknown
    choices=np.unique(np.r_[-1.,scores,np.nextafter(scores,np.inf),1.])
    def utility(t):
        accept=scores>=t
        return .5*(np.mean((accept&(pred==truth))[known])+np.mean((~accept)[~known]))
    return float(max(choices,key=lambda t:(utility(t),t)))


def quality(rows,unknown):
    # Participant-cluster macro scores also shown; repeated windows are not
    # independent observations of knowledge truth.
    def count(rs):
        return dict(n=len(rs),known=sum(y!=unknown for _,y,p in rs),unknown=sum(y==unknown for _,y,p in rs),
                    correct_known=sum(y!=unknown and p==y for _,y,p in rs),wrong_known=sum(y!=unknown and p is not None and p!=y for _,y,p in rs),
                    refused_known=sum(y!=unknown and p is None for _,y,p in rs),false_unknown=sum(y==unknown and p is not None for _,y,p in rs),
                    refused_unknown=sum(y==unknown and p is None for _,y,p in rs))
    c=count(rows);groups=defaultdict(list)
    for r in rows:groups[r[0]].append(r)
    gc=[count(v) for v in groups.values()]
    c['participant_macro_known_correct']=float(np.mean([x['correct_known']/x['known'] for x in gc if x['known']]))
    c['participant_macro_unknown_refusal']=float(np.mean([x['refused_unknown']/x['unknown'] for x in gc if x['unknown']]))
    c['participants']=len(gc)
    return c


def panel(observations,seed,width,unknown):
    rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1] for r in observations)))
    fit_users=set(map(int,users[:12]));cal_users=set(map(int,users[12:19]));held_users=set(map(int,users[19:]))
    assert not fit_users&cal_users and not fit_users&held_users and not cal_users&held_users
    fit=[r for r in observations if r[1] in fit_users and r[2]!=unknown]
    cal=[r for r in observations if r[1] in cal_users];held=[r for r in observations if r[1] in held_users]
    x=np.stack([r[3] for r in fit]);mean=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    def standard(row):return (row[3]-mean)/scale
    lay=Layout(width=width);bank=NativeKnowledgeCore(8,lay,capacity=len(fit),seed=seed)
    chart=LocalPhaseChart.gaussian(lay,8,seed+810,bandwidth=np.sqrt(8.))
    base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32) for d in lay.roles))
    def encode(row):
        u=standard(row);code=base
        for i,r in enumerate(ROLES):code=chart.orient(code,u[i],(r,))
        return code
    # Source projection and role geometry never consume labels. ZAP stays
    # uniform to isolate C; same bank and eligibility in both exact readers.
    for i,r in enumerate(fit):
        c=encode(r);zone=i%bank.zones;energy=[float(k==zone) for k in range(bank.zones)]
        a=bank.plan(c,energy,[0.]*bank.zones,[.5]*4,1,adaptive=False)
        assert bank.acquire(r[0],c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True))
    pinned=bank.fingerprint();session=LocalReadingSession(bank)
    lookup={r[0]:r[2] for r in fit};flat=np.stack([standard(r).reshape(-1) for r in fit])
    # Strong exact Euclidean comparator retains all standardized 24 physical
    # coordinates (float64 192 bytes/page, below the same HKB payload budget).
    # It is not artificially projected or given fewer observations.
    def euclid(row):
        d=np.sum((flat-standard(row).reshape(-1))**2,axis=1);j=int(np.argmin(d))
        return float(np.exp(-d[j]/(2.*24.))),fit[j][2]
    def query(row,threshold=-1.,progressive=False,adaptive_order=False):
        c=encode(row);a=bank.plan(c,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones,adaptive=False)
        r=session.read(c,a,threshold=threshold,limit=1,progressive=progressive,adaptive_order=adaptive_order)
        return r,c,a
    cal_scores=[];cal_pred=[];cal_flat=[];cal_flat_pred=[]
    for row in cal:
        r,_,_=query(row)
        cal_scores.append(r.hits[0].score);cal_pred.append(lookup[r.hits[0].page.key]);sc,k=euclid(row);cal_flat.append(sc);cal_flat_pred.append(k)
    truth=[r[2] for r in cal]
    threshold=calibrated_threshold(cal_scores,cal_pred,truth,unknown)
    flat_threshold=calibrated_threshold(cal_flat,cal_flat_pred,truth,unknown)
    # Guard thresholds just above a max score (<=1 required by native API).
    threshold=min(1.,threshold)
    results=[];baseline=[];unthresholded=[];flat_unthresholded=[];timings=defaultdict(list)
    counts=defaultdict(lambda:defaultdict(int));staged=0;parity=0
    for i,row in enumerate(held):
        c=encode(row);a=bank.plan(c,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones,adaptive=False)
        rr={}
        for mode in ('dense','progressive','adaptive_order') if i%2 else ('adaptive_order','progressive','dense'):
            t=time.perf_counter_ns();r=session.read(c,a,threshold=threshold,limit=1,progressive=mode!='dense',adaptive_order=mode=='adaptive_order');timings[mode].append((time.perf_counter_ns()-t)/1e6);rr[mode]=r
            for key in ('metadata_pages','roles_read','interaction_blocks_read','payload_bytes_read','source_fingerprint_bytes','query_interactions','page_authority_reads'):
                counts[mode][key]+=getattr(r.counts,key)
        assert records(rr['dense'])==records(rr['progressive'])==records(rr['adaptive_order']);parity+=1
        r=rr['progressive'];results.append((row[1],row[2],lookup[r.hits[0].page.key] if r.hits else None))
        # Full exact top1 with no threshold separately reports pure retrieval.
        u=session.read(c,a,threshold=-1,limit=1);unthresholded.append((row[1],row[2],lookup[u.hits[0].page.key]))
        t=time.perf_counter_ns();sc,k=euclid(row);timings['euclid'].append((time.perf_counter_ns()-t)/1e6)
        baseline.append((row[1],row[2],k if sc>=flat_threshold else None));flat_unthresholded.append((row[1],row[2],k))
        if i<32:
            x=session.read(c,a,zones=a.zones[:4],threshold=threshold,limit=1);y=session.read(c,a,zones=a.zones[4:],threshold=threshold,limit=1)
            merged=session.merge_zones(x,y);assert merged.certified_global_topk and records(merged)==records(r);staged+=1
    assert bank.fingerprint()==pinned
    return dict(seed=seed,width=width,excluded_activity=unknown,fit_participants=sorted(fit_users),cal_participants=sorted(cal_users),held_participants=sorted(held_users),
                fit_pages=len(fit),cal_windows=len(cal),held_windows=len(held),threshold=threshold,flat_threshold=flat_threshold,
                page_bytes=bank.page_bytes,flat_descriptor_bytes=flat.nbytes,phase_chart_bytes=chart.logical_bytes,persistent_extra_page_bytes=0,
                parity=parity,staged_parity=staged,counts={m:dict(v) for m,v in counts.items()},latency_median_ms={m:statistics.median(v) for m,v in timings.items()},
                quality_fpe=quality(results,unknown),quality_euclid=quality(baseline,unknown),known_top1_fpe=quality(unthresholded,unknown)['correct_known'],
                known_top1_euclid=quality(flat_unthresholded,unknown)['correct_known'],bank_fingerprint_unchanged=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ob=load(a.hapt)
    out=dict(qualification='real HAPT physical transition windows; detached HKB component, labels external; synthetic Event receipts not native spike evidence',
             source_sha=HAPT_SHA,source_windows=len(ob),source_participants=len(set(r[1] for r in ob)),
             panels=[panel(ob,s,w,u) for s,w,u in ((73131,256,7),(73133,512,9),(73139,256,12))])
    data=json.dumps(out,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
