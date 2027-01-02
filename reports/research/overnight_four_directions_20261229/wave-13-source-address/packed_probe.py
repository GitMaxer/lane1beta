"""Use actual admitted frozen source reference codes, then separate synthetic throughput."""
import argparse,json,random,time,statistics
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from competition import *
from local_rules import storkey,variant
from structural import ref
from packed import *
from layout import exact
from probe import sha,PIN

def scale(path):
    d=json.load(open(path))['result'];x=torch.tensor([r['frozen_cue'] for r in d['rows']]).unsqueeze(1);n=x.shape[-1]
    bank=build(torch.zeros(n,n),torch.zeros(n,n),torch.zeros(n,n),x,x,[r['prompt'] for r in d['rows']]);st=variant(bank,w=storkey(x))
    codes={r['eid']:pack(bank.anchors[i]) for i,r in enumerate(d['rows'])}
    queries=[]
    for r in d['queries']:
        z=noisy(x[r['i']],.2,d['seed']*10000+r['i']);out,_,_=retrieve(st,z,6,'source_proj')
        assert score(out,bank.anchors,r['i'])==r['source_score']
        queries.append(dict(i=r['i'],owner=r['eid'],q=pack(out),noise=.2))
    return dict(seed=d['seed'],group='scale',codes=codes,queries=queries)

def structural(a,seed):
    d=json.load(open(a.dir/f'struct_{seed}.json'))['result'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic
    x=torch.tensor([r['refs']['detail']['cue'] for r in d['rows']]).unsqueeze(1);n=x.shape[-1]
    bank=build(torch.zeros(n,n),torch.zeros(n,n),torch.zeros(n,n),x,x,[r['source'] for r in d['rows']]);st=variant(bank,w=storkey(x))
    codes={r['eid']:pack(bank.anchors[i]) for i,r in enumerate(d['rows'])}
    receipt={r['eid']:tuple(r['ids']) for r in d['rows']}
    queries=[]
    for q in d['queries']:
        cue,_,_=ref(c,h,q['source'],'detail')
        if q['owner'] is not None:assert sha(cue)==d['rows'][q['i']]['refs']['detail']['cue_sha']
        for noise in (.0,.2,.5):
            z=noisy(cue,noise,seed*10000+q['i']);out,_,_=retrieve(st,z,6,'source_proj')
            queries.append(dict(i=q['i'],owner=q['owner'],q=pack(out),noise=noise,receipt_ids=tuple(exact(' '+q['source']))))
    return dict(seed=seed,group='structural',codes=codes,queries=queries,receipts=receipt)

def run(panel,radius):
    idx=MIH(panel['codes']);rows=[]
    for q in panel['queries']:
        exact_top=flat_knn(panel['codes'],q['q'])
        hit=idx.radius(q['q'],radius)
        assert hit['ranked']==[x for x in exact_top if x[0]<=radius]
        receipt=None
        if 'receipts' in panel:
            m=[eid for _,eid in hit['ranked'] if panel['receipts'][eid]==q['receipt_ids']]
            if len(m)==1:receipt=m[0]
        rows.append(dict(i=q['i'],owner=q['owner'],noise=q['noise'],flat=exact_top,radius=hit,receipt=receipt))
    return dict(seed=panel['seed'],group=panel['group'],radius=radius,owners=len(panel['codes']),rows=rows)

def bench(seed,panel,radius,ns=(56,1000,10000,50000)):
    # Only performance synthetic distractors; no scientific semantic accuracy.
    rng=random.Random(seed);results=[]
    qs=[r['q'] for r in panel['queries']][:12]
    for n in ns:
        codes=dict(panel['codes'])
        for i in range(len(codes),n):codes[i]=rng.getrandbits(128)
        t0=time.perf_counter();idx=MIH(codes);build_ms=(time.perf_counter()-t0)*1000
        tf=[];ti=[];cand=[];ins=[]
        for _ in range(3):
            t=time.perf_counter();x=[flat_knn(codes,q) for q in qs];tf.append((time.perf_counter()-t)*1e3)
            t=time.perf_counter();y=[idx.radius(q,radius) for q in qs];ti.append((time.perf_counter()-t)*1e3)
            assert all(b['ranked']==[u for u in aa if u[0]<=radius] for aa,b in zip(x,y))
            cand.extend(b['n_candidates'] for b in y);ins.extend(b['inspections'] for b in y)
        results.append(dict(n=n,queries=len(qs),flat_ms=statistics.median(tf),index_ms=statistics.median(ti),build_ms=build_ms,
                            avg_verified_candidates=sum(cand)/len(cand),avg_inspected_bucket_entries=sum(ins)/len(ins),
                            probes=idx.radius(qs[0],radius)['probe_count'],logical_postings=n*idx.parts))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    panels=[scale(a.dir/f'address_scale_{s}.json') for s in (153,154)]+[structural(a,s) for s in (155,156)]
    # Fixed calibration from known 20%-noise actual exact-source cases only.
    radius=max((p['codes'][q['owner']]^q['q']).bit_count() for p in (panels[0],panels[2]) for q in p['queries'] if q['owner'] is not None and q['noise']==.2)
    results=[run(p,radius) for p in panels]
    out=dict(radius=radius,calibration_seeds=[153,155],heldout_seeds=[154,156],runs=results,benchmark=bench(170,panels[0],radius))
    (a.dir/'packed_metrics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print('radius',radius)
    for r in results:
        for noise in (.0,.2,.5):
            q=[x for x in r['rows'] if x['noise']==noise and x['owner'] is not None];n=[x for x in r['rows'] if x['noise']==noise and x['owner'] is None]
            if q:print(r['seed'],noise,'flat',sum(x['flat'][0][1]==x['owner'] for x in q),'radius',sum(x['owner'] in [v[1] for v in x['radius']['ranked']] for x in q),'N',len(q),'unknown proposed',sum(bool(x['radius']['ranked']) for x in n),'unknown N',len(n))
