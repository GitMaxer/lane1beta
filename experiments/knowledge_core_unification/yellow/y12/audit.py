"""Audit matched phase routes; reuse exact Y08 training subset audit."""
import argparse,hashlib,importlib.util,inspect,json,tempfile,textwrap
from pathlib import Path
from collections import Counter
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/'y08'/'audit.py'
if hashlib.sha256(P.read_bytes()).hexdigest()!='b3a0bf9ab913651d253b20ea7d444386fe31e38e0a6dddaed715524de969b4a3':raise RuntimeError('exact completed Y08 independent audit required')
spec=importlib.util.spec_from_file_location('y08_training_subset_audit',P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
req,sha,st,score,arr,check_nested=base.req,base.sha,base.st,base.score,base.arr,base.check_nested
from relation_audit import check_mix
def audit(path):
    h=hashlib.sha256();rows=[]
    with open(path,'rb')as f:
        for l in f:h.update(l);rows.append(json.loads(l))
    start=rows[0];terminal=rows[-1];req(start['stage']=='start'and terminal['stage']=='terminal','raw endpoint')
    seed=start['seed'];req(seed in (3043,3061)and start['regime']=='protect','fixed phase seed')
    if terminal['status']!='COMPLETE':return dict(status='NOT_QUALIFIED',seed=seed,terminal=terminal,raw_sha256=h.hexdigest())
    # Derived exact JSONL subset contains unchanged training receipts and
    # pristine/context/fact panels; only terminal derived summary narrowed.
    # This is not a claim that the subset bytes equal complete raw evidence.
    src=textwrap.dedent(inspect.getsource(base.audit));needle="seed in (2963,2971)"
    req(src.count(needle)==1,'exact Y08 independent audit seam')
    ns=dict(vars(base));exec(compile(src.replace(needle,"seed in (3043,3061)"),'<Y08 exact audit for prospectively declared Y12 seeds>','exec'),ns)
    with tempfile.TemporaryDirectory()as d:
        sub=Path(d)/'training-subset.jsonl'
        with sub.open('w')as f:
            for r in rows:
                if r['stage']=='panel'and r['mode']not in ('stock','context','fact'):continue
                if r['stage']=='terminal':
                    r=dict(r,panels={m:{k:v for k,v in r['panels'][m].items()if k not in ('onset','learned_eos')}for m in ('context','fact')})
                f.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        common=ns['audit'](sub)
    req(common['status']=='INDEPENDENT_Y08_A72_AUDIT_PASS','independent common A72 receipt audit')
    cases={r['key']:r for r in start['cases']};decl={d['source_id']:d for d in start['source_declaration']}
    captured={(tuple(w['key']),w['context'],w['operation']):t['actual_training_target_ids']for w,t in zip(st(rows,'relation_ca3_write'),st(rows,'relation_native_trace'))}
    panels={(r['tag'],r['mode'],r['key']):r for r in st(rows,'panel')};held=[k for k,c in cases.items()if c['split']in ('held_wrapper','held_inverse_combo')];neg=[k for k,c in cases.items()if c['split']=='negative']
    modes=('context','fact','onset','continuation')
    exp={('stock-initial','stock',k)for k in held}|{('post-A',m,k)for m in modes for k in held}|{('negative',m,k)for m in ('fact','onset','continuation')for k in neg}
    req(set(panels)==exp and len(panels)==98 and len(st(rows,'panel'))==98,'98 matched actual panels')
    anchor=st(rows,'wave_anchor')[-1];stats=Counter();summary={}
    for (tag,m,k),r in panels.items():
        actual=r['actual'];want=cases[k]['response_ids']+[50256] if k in held else None
        req(r['owner_after']==(start['owner']if tag=='stock-initial'else terminal['final_owner']) and (tag=='stock-initial' or r['sidecar_after']==anchor['sidecar']),'actual matched read owner restore')
        phys=st(r['events'],'physical');clock=0 if tag=='stock-initial'else 720
        req(len(phys)==actual['physical_ticks']and [p['tick']for p in phys]==list(range(clock+1,clock+1+len(phys))),'actual eval clock')
        req(len(r['ranks'])==len(r['receipts'])==actual['decision_count'],'actual free positions')
        for q,rc,d in zip(r['ranks'],r['receipts'],actual['raw_decisions']):
            v=score(q);pred=int(v.argmax());req(q['eventful']==rc['eventful']==d['eventful']and q['position']==rc['position']==d['position'],'actual decoded position')
            if q['eventful']:
                req(q['winner']==rc['argmax']==d['argmax']==pred,'actual native full vocab winner')
                if q['target']is not None:req(q['rank']==1+int((v>v[q['target']]).sum()),'actual native target rank')
        exact=(actual['decision_ids']==want and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==cases[k]['response'])if want else None
        req(r['exact']==exact and (tag!='stock-initial' or not exact and r['ranks'][0]['eventful']),'actual name+learned EOS')
        if tag=='stock-initial':req(not r['scoped'],'pristine stock scope');continue
        sc=r['scoped'];sel=[x for x in st(sc,'relation_selected')if x['authority']]
        tx=st(sc,'relation_token_transport');out=st(sc,'relation_token_result');aa=st(sc,'relation_apical');phase=st(sc,'phase_route')
        req(len(tx)==len(out)==len(aa),'actual relation token scope')
        phases={x['pos']:x for x in phase};req(len(phases)==len(phase),'one phase per token')
        for t,o,a in zip(tx,out,aa):
            check_mix(t,o);windows=o['window_receipts'];pt=[tick for win in windows for tick in win['frame_ticks']]
            req(1<=len(windows)<=2 and pt==o['physical_frame_ticks']and windows[-1]['frame_ticks']==o['decoder_frame_ticks'],'actual native recovery windows')
            rc=r['receipts'][o['pos']];req(rc['physical_frame_ticks']==pt and rc['frame_ticks']==o['decoder_frame_ticks']and rc['windows']==windows,'independent actual distribution receipt')
            stats['recovery_windows']+=len(windows)-1
            q=phases.get(o['pos'])
            if m=='context' or not t['source_proposal']:req(q is None and a['trace_status']!='unique','no unauthorized phase authority');continue
            req(q is not None and q['route']==m and q['source']==k and q['prefix']==o['prefix'] and not q['execution_permitted'],'actual current fact phase join')
            allowed=m=='fact' or (m=='onset'and o['pos']==0)or(m=='continuation'and o['pos']>0)
            req(q['phase_allowed']==allowed and q['issued']==(q['current_trace']and allowed)and (a['trace_status']=='unique')==q['issued'],'actual phase-selective withholding')
            if q['current_trace']:
                d=decl[k];f=(tuple(d['address']),d['context']['literal'],d['operation'])
                req(k in held and sel and f in captured and q['row']==sel[0]['row']and q['trace_sha']==data_sha256(captured[f])and q['prefix']==captured[f][:q['pos']],'current actual acquired trace not target')
                stats[f'{m}_qualified_pos{q["pos"]}']+=1
                if q['issued']:stats[f'{m}_issued_pos{q["pos"]}']+=1
            if tag=='negative':req(not q['current_trace']and not q['issued'],'negative hidden fact authority')
    for m in modes:
        p={k:panels['post-A',m,k]for k in held}
        summary[m]=dict(wrapper=sum(r['exact']for r in p.values()if r['split']=='held_wrapper'),inverse=sum(r['exact']for r in p.values()if r['split']=='held_inverse_combo'),pairs=sum(bool(p[f'held-0-{i}-giver']['exact']and p[f'held-1-{i}-giver']['exact'])for i in range(4)),eventless=sum(r['actual']['eventless_decisions']for r in p.values()),exact=sum(r['exact']for r in p.values()),onset=sum(r['ranks'][0]['eventful']and r['ranks'][0]['winner']==r['expected'][0]for r in p.values()),learned_eos=sum(r['actual']['learned_eos']for r in p.values()))
    req(summary==terminal['panels'],'independent terminal held result')
    causal={}
    for a,b in (('context','continuation'),('fact','onset')):
        counts=Counter()
        for k in held:
            r,s=panels['post-A',a,k],panels['post-A',b,k]
            counts['score']+=int(r['ranks'][0]['score_f32_sha256']==s['ranks'][0]['score_f32_sha256'])
            counts['rank']+=int(r['ranks'][0]==s['ranks'][0]);counts['receipt']+=int(r['receipts'][0]==s['receipts'][0])
            p=[x for x in st(r['events'],'physical')if x['prep'] or x['position']==0];q=[x for x in st(s['events'],'physical')if x['prep'] or x['position']==0]
            counts['physical']+=int(p==q)
        causal[f'{a}/{b}']=dict(counts)
    return dict(status='INDEPENDENT_Y12_PHASE_AUDIT_PASS',seed=seed,raw_sha256=h.hexdigest(),raw_bytes=Path(path).stat().st_size,common_y08_subset=common,panels=summary,phase_stats=dict(stats),causal_onset_parity=causal,train_ticks=720,eval_ticks=sum(r['actual']['physical_ticks']for r in panels.values()),captured_events=72,score_vectors=144+sum(len(r['ranks'])for r in panels.values()),typed_arrays=sum(check_nested(r)for r in rows),execution_permitted=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('terminal','common_y08_subset')},sort_keys=True))
if __name__=='__main__':main()
