"""Independent actual native full-route parity audit of combined exact accelerators."""
import argparse,hashlib,importlib.util,json
from collections import Counter
from pathlib import Path
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from relation_audit import check_mix,typed
p=Path(__file__).resolve().parents[1]/'y08'/'audit.py'
spec=importlib.util.spec_from_file_location('y08_validation_helpers',p);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
req,st,score,check_nested=b.req,b.st,b.score,b.check_nested
def audit(path):
    hash=hashlib.sha256();rows=[]
    with open(path,'rb')as f:
        for l in f:hash.update(l);rows.append(json.loads(l))
    start=rows[0];terminal=rows[-1];req(start['stage']=='start'and terminal['stage']=='terminal','raw endpoint')
    seed=start['seed'];req(seed in (3101,3119),'fixed native seed')
    if terminal['status']!='COMPLETE':return dict(status='NOT_QUALIFIED',seed=seed,terminal=terminal,raw_sha256=hash.hexdigest())
    cases={r['key']:r for r in start['cases']};decl={d['source_id']:d for d in start['source_declaration']}
    req(len(cases)==len(decl)==54 and terminal['train_ticks']==240 and terminal['rows']==8 and terminal['captures']['events']==24 and not terminal['release_permitted'],'actual one-wave owner')
    for k,c in cases.items():
        if c['response']is not None:req(c['response'].encode()not in c['prompt'].encode()and not set(c['response_ids'])&set(c['prompt_ids']),'teacher absent from input')
    train=st(rows,'training');req(len(train)==1 and train[0]['physical_ticks']==240 and train[0]['expected_positions']==48,'24 actual train lessons')
    tr=st(rows,'relation_native_trace');wr=st(rows,'relation_ca3_write');nw=st(rows,'ca3_write')
    req(len(tr)==len(wr)==len(nw)==24,'actual native write/trace receipts')
    captured={}
    for t,w,n in zip(tr,wr,nw):
        k=w['source'];c=cases[k];d=decl[k]
        req(k==t['source']==n['key']and w['row']==t['row']==n['selected']and w['key']==d['address']and w['context']==d['context']['literal'],'current native stable source')
        req(typed(n['q'],64)==w['q_sha']and w['input_stimulus_ids']==n['stimulus_ids']and w['training_response_content_ids']==n['response_content_ids']==c['response_ids']and t['actual_training_target_ids']==c['response_ids']+[50256],'actual acquired trace lineage')
        captured[(tuple(w['key']),w['context'],w['operation'])]=t['actual_training_target_ids']
    req(len(captured)==12,'12 acquired distinct facts')
    anchor=st(rows,'anchor')[0];req(anchor['owner']==terminal['final_owner']and anchor['bank']==wr[-1]['bank_after']and anchor['fact_counts']==terminal['captures'],'actual trained owner')
    tt=st(rows,'relation_token_transport');oo=st(rows,'relation_token_result');ww=st(rows,'writer')
    req(len(tt)==len(oo)==len(ww)==48,'actual teacher and score inventory')
    for t,o,w in zip(tt,oo,ww):
        check_mix(t,o);req(t['mode']=='context'and o['physical_frame_ticks']==w['receipt']['ticks']and t['pos']==w['receipt']['position'],'actual original native teacher clock join')
    panels={(r['tag'],r['mode'],r['key']):r for r in st(rows,'panel')};held=[k for k,c in cases.items()if c['split']in ('held_wrapper','held_inverse_combo')];neg=[k for k,c in cases.items()if c['split']=='negative']
    tags={'held':held,'negative':neg,'revoked-query':['held-0-0-giver'],'revoked-fact-and-sibling':['held-0-1-giver','held-1-1-giver']}
    expected={(tag,m,k)for tag,keys in tags.items()for k in keys for m in ('base','optimized')}
    req(set(panels)==expected and len(panels)==50 and len(st(rows,'panel'))==50,'actual 25 paired cases')
    parity={r['tag']:r for r in st(rows,'parity')};req(set(parity)==set(tags),'4 paired reports')
    fields=('actual','ranks','receipts','events','scoped','owner_after','sidecar_after','clone_sha')
    for tag,keys in tags.items():
        a=parity[tag];req(a['keys']==keys and a['comparisons']==len(keys)*len(fields)and not a['mismatches'],'actual exact paired report')
        for k in keys:
            x,y=panels[tag,'base',k],panels[tag,'optimized',k]
            req(all(x[f]==y[f]for f in fields),'actual native output/frame/scope owner parity')
    counts=Counter()
    for (tag,m,k),r in panels.items():
        actual=r['actual'];req(r['owner_after']==anchor['owner']and r['sidecar_after']==anchor['sidecar'],'same owner restored')
        phys=st(r['events'],'physical');req(len(phys)==actual['physical_ticks']and [p['tick']for p in phys]==list(range(241,241+len(phys))),'actual clock')
        req(len(r['ranks'])==len(r['receipts'])==actual['decision_count'],'actual free positions')
        for q,rc,d in zip(r['ranks'],r['receipts'],actual['raw_decisions']):
            v=score(q);pred=int(v.argmax());req(q['eventful']==rc['eventful']==d['eventful'],'actual score event')
            if q['eventful']:req(q['winner']==rc['argmax']==d['argmax']==pred,'actual native score winner')
        sc=r['scoped'];sel=[x for x in st(sc,'relation_selected')if x['authority']]
        tx=st(sc,'relation_token_transport');out=st(sc,'relation_token_result');ap=st(sc,'relation_apical')
        req(len(tx)==len(out)==len(ap),'actual relation token scope')
        for t,o,a in zip(tx,out,ap):
            check_mix(t,o)
            rc=r['receipts'][o['pos']];req(o['physical_frame_ticks']==rc['physical_frame_ticks']and o['decoder_frame_ticks']==rc['frame_ticks']and o['window_receipts']==rc['windows'],'actual physical/native recovered suffix join')
            if a['trace_status']=='unique':
                d=decl[k];fact=(tuple(d['address']),d['context']['literal'],d['operation']);req(fact in captured and sel and a['row']==sel[0]['row']and a['trace_sha']==data_sha256(captured[fact])and a['prefix']==captured[fact][:a['pos']],'actual acquired trace and committed prefix')
                req(tag=='held'or (tag=='revoked-fact-and-sibling'and k=='held-1-1-giver'),'no stale or negative authority')
                counts['unique_onset'if a['pos']==0 else'unique_continuation']+=1
        if tag in ('negative','revoked-query')or(tag=='revoked-fact-and-sibling'and k=='held-0-1-giver'):
            req(not any(a['trace_status']=='unique'for a in ap),'negative/revoked actual trace denied')
        if tag=='revoked-query':req(not sel and all(not t['source_proposal']for t in tx),'actual revoked context source denied')
        if tag=='revoked-fact-and-sibling'and k=='held-1-1-giver':req(any(a['trace_status']=='unique'and a['pos']==0 for a in ap),'unaffected sibling maintains acquired trace')
    return dict(status='INDEPENDENT_Y16_NATIVE_PARITY_PASS',seed=seed,raw_sha256=hash.hexdigest(),raw_bytes=Path(path).stat().st_size,typed_arrays=sum(check_nested(r)for r in rows),score_vectors=48+sum(len(r['ranks'])for r in panels.values()),train_ticks=240,eval_ticks=sum(r['actual']['physical_ticks']for r in panels.values()),captured_events=24,matched_cases=25,actual_receipt_field_comparisons=200,counts=dict(counts),paired_wall_seconds={k:{'base':v['base_seconds'],'optimized':v['optimized_seconds']}for k,v in parity.items()},index_probes=terminal['index_probes'],index_examined=terminal['index_examined'],execution_permitted=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k!='terminal'},sort_keys=True))
if __name__=='__main__':main()
