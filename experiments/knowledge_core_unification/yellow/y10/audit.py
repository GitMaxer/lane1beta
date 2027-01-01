"""Independent actual cue-only A72 context contrast audit; no native owner."""
import argparse,hashlib,importlib.util,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from relation_audit import check_mix,typed
spec=importlib.util.spec_from_file_location('y08_receipt_helpers',Path(__file__).resolve().parents[1]/'y08'/'audit.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
req,sha,st,score,arr,check_nested=common.req,common.sha,common.st,common.score,common.arr,common.check_nested
def unit(x):
    n=np.linalg.norm(x);req(n>1e-6,'finite contrast direction');return x/n
def block(role):return slice(24,48)if role=='giver'else slice(0,24)
def expected(raw,role,mu,mode):
    if mode=='raw' or mode=='unenrolled_raw':return raw.copy()
    a=block(role);u=unit(raw[a]);z=unit(u-mu)
    if mode=='sham':
        k=np.cos(np.arange(24,dtype=np.float64)*(2*math.pi*5/24))
        t=unit(k-(k@u)*u);co=np.clip(u@z,-1.,1.)
        z=unit(co*u+math.sqrt(max(0.,1-co*co))*t)
    y=raw.copy();y[a]=z*np.linalg.norm(raw[a]);return y
def check_geometry(records,transport,centers,groups,mode,decl,frame_pin):
    target=[t for t in transport if t['source_proposal'] and t['mode']!='off']
    req(len(records)==len(target),'one contrast per genuinely current source proposal')
    angles=[]
    for r,t in zip(records,target):
        sid=r['source'];d=decl[sid];role=d['cue']['role'];key=(role,d['context']['literal'])
        req(r['source']==t['source'] and r['role']==role and r['context']==key[1] and r['frame_pin']==frame_pin and not r['execution_permitted'],'actual source-bound frozen transport')
        raw=arr(r['raw']).astype(np.float64);eff=arr(r['effective']).astype(np.float64);x=arr(r['native']).astype(np.float64);y=arr(r['transmitted']).astype(np.float64)
        req(r['raw']==t['context_residual'] and r['native']==t['native_mesh'] and r['transmitted']==t['transported_mesh'] and r['applied']==t['applied'],'actual native transported bytes join')
        kind=mode if key in groups else 'unenrolled_raw'
        req(r['geometry']==kind,'known enrolled context only')
        if key in groups:req(np.allclose(unit(raw[block(role)]),groups[key],rtol=0.,atol=3e-7),'frozen training context direction')
        z=expected(raw,role,centers[role],kind)
        req(np.max(np.abs(z-eff))<=3e-6 and np.linalg.norm(eff)-np.linalg.norm(raw)<2e-6,'independent context transform')
        axis=np.r_[0:24,48:64] if role=='giver'else np.r_[24:64]
        req(np.array_equal(raw[axis],eff[axis]),'untouched role operation/query coordinates')
        if r['applied']:
            u=unit(x);tan=unit(eff-(eff@u)*u);pred=unit(math.cos(.125)*u+math.sin(.125)*tan)*np.linalg.norm(x)
            req(np.max(np.abs(pred-y))<3e-6*max(1.,np.linalg.norm(x)),'actual native context rotation from effective vector')
        else:req(np.array_equal(x,y),'unsupported transport must be exact input')
        angles.append(float(unit(raw[block(role)])@unit(eff[block(role)])))
    return angles

def audit(path):
    h=hashlib.sha256();rows=[]
    with open(path,'rb')as f:
        for l in f:h.update(l);rows.append(json.loads(l))
    start=rows[0];terminal=rows[-1];req(start['stage']=='start'and terminal['stage']=='terminal','raw endpoint')
    seed=start['seed'];mode=start['regime'];req(seed in (3023,3037)and mode in ('raw','center','sham'),'fixed prospective arm')
    if terminal['status']!='COMPLETE':return dict(status='NOT_QUALIFIED',seed=seed,regime=mode,terminal=terminal,raw_sha256=h.hexdigest())
    cases={r['key']:r for r in start['cases']};decl={d['source_id']:d for d in start['source_declaration']}
    req(len(cases)==len(decl)==54 and terminal['train_ticks']==720 and not terminal['release_permitted'],'fixed source scope')
    for k,c in cases.items():
        if c['response'] is not None:req(c['response'].encode() not in c['prompt'].encode() and not set(c['response_ids'])&set(c['prompt_ids']),'teacher leaked into source')
    ia=st(rows,'initial_anchor')[0];req(sha(json.dumps(ia['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==ia['sha256'] and ia['body']['owner']==start['owner'],'pristine anchor')
    train=st(rows,'training');anchors=st(rows,'wave_anchor');req(len(train)==len(anchors)==3,'A72 waves')
    trainkeys=[k for k,c in cases.items()if c['split']=='train'];req(len(trainkeys)==24,'24 sources');schedule=[]
    for i,(r,a)in enumerate(zip(train,anchors),1):
        off=5*i%24;keys=trainkeys[off:]+trainkeys[:off]
        req(r['wave']==a['wave']==i and r['lessons']==keys and r['physical_ticks']==240 and r['start_tick']==240*(i-1) and r['end_tick']==a['clock']==240*i and r['expected_positions']==48 and r['scored']+r['eventless']==48 and a['fact_counts']['events']==24*i,'exact source/clock/capture schedule')
        schedule.extend(keys)
    writes=st(rows,'relation_ca3_write');native=st(rows,'ca3_write');traces=st(rows,'relation_native_trace');req(len(writes)==len(native)==len(traces)==72 and [w['source']for w in writes]==schedule,'actual writer/trace count')
    captured={};keys_to_row={};events=set()
    for w,n,t in zip(writes,native,traces):
        k=w['source'];c=cases[k];d=decl[k];key=tuple(w['key'])
        req(k==n['key']==t['source'] and w['row']==n['selected']==t['row'] and w['key']==d['address'] and w['context']==t['context']==d['context']['literal'],'actual native stable row/source')
        req(typed(n['q'],64)==w['q_sha'] and w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids']==c['response_ids'] and t['actual_training_target_ids']==c['response_ids']+[50256],'actual original trace payload join')
        req(t['event_id']not in events and t['fact_status']=='QUALIFIED' and t['postwrite_source_score']>=.25 and not t['bank_counts']['quarantined'],'actual fact event and native support');events.add(t['event_id'])
        if key in keys_to_row:req(w['admission']=='MERGE' and w['row']==keys_to_row[key],'same-key native row')
        else:req(w['admission']=='APPEND' and w['row']not in keys_to_row.values(),'new stable row');keys_to_row[key]=w['row']
        fact=(key,w['context'],w['operation']);payload=t['actual_training_target_ids']
        if fact in captured:req(captured[fact]==payload,'same training fact payload')
        captured[fact]=payload
    req(len(captured)==12 and len(keys_to_row)==8 and terminal['rows']==8 and terminal['captures']['events']==72,'actual twelve contextual slots/eight stable rows')
    req(all(a['bank_after']==b['bank_before']and a['side_after']==b['side_before']for a,b in zip(writes,writes[1:])) and writes[-1]['bank_after']==anchors[-1]['bank'],'exact staged owner bank chain')
    panels={(r['tag'],r['mode'],r['key']):r for r in st(rows,'panel')};held=[k for k,c in cases.items()if c['split']in ('held_wrapper','held_inverse_combo')];neg=[k for k,c in cases.items()if c['split']=='negative']
    cat=tuple(f'train-{ctx}-{i}-{role}-{w}'for ctx in (0,1)for i,role in ((0,'giver'),(ctx,'receiver'))for w in (0,1))
    exp={('stock-initial','stock',k)for k in held}|{('catalog','context',k)for k in cat}|{('post-A',m,k)for m in ('context','fact')for k in held}|{('negative','fact',k)for k in neg}
    req(set(panels)==exp and len(panels)==62 and len(st(rows,'panel'))==62,'62 fixed actual panels')
    frame=st(rows,'frame')[0];req(len(frame['records'])==8 and frame['pin']==terminal['frame_pin'] and frame['source_only'],'frozen actual eight training receipts')
    groups={};centers={}
    for rec in frame['records']:
        k=rec['source'];r=panels['catalog','context',k];t=st(r['scoped'],'relation_token_transport')
        d=decl[k];key=(d['cue']['role'],d['context']['literal'])
        req(len(t)==1 and t[0]['source']==k and t[0]['source_proposal'] and t[0]['applied'] and rec['role']==key[0] and rec['context']==key[1],'actual cold catalog source')
        u=unit(arr(t[0]['context_residual']).astype(np.float64)[block(key[0])])
        req(np.allclose(u,arr(rec['unit']),rtol=0.,atol=2e-7),'actual enrolled literal context vector')
        if key in groups:req(np.allclose(groups[key],u,rtol=0.,atol=2e-7),'wrapper invariant context')
        else:groups[key]=u
    req(len(groups)==4,'two contexts per role')
    import torch
    for role in ('giver','receiver'):
        centers[role]=np.stack([v for (r,c),v in groups.items()if r==role]).mean(0)
        req(np.allclose(centers[role],arr(frame['centers'][role]),rtol=0.,atol=2e-7),'actual freeze center')
    req(data_sha256([torch.from_numpy(arr(frame['centers'][r]).copy())for r in ('giver','receiver')])==frame['pin'],'frozen center digest')
    transports=st(rows,'relation_token_transport');outs=st(rows,'relation_token_result');writers=st(rows,'writer');ap=st(rows,'relation_apical')
    req(len(transports)==len(outs)==len(writers)==len(ap)==144,'actual teacher inventory')
    angles=check_geometry(st(rows,'contrast_transport'),transports,centers,groups,mode,decl,frame['pin'])
    stats=Counter()
    for i,(t,o,w,a) in enumerate(zip(transports,outs,writers,ap)):
        v=check_mix(t,o);w=w['receipt'];k=schedule[i//2];pos=i%2;target=(cases[k]['response_ids']+[50256])[pos]
        req(len(o['window_receipts'])==1 and o['decoder_frame_ticks']==o['physical_frame_ticks']==o['window_receipts'][0]['frame_ticks'],'one native training window')
        req(t['source']==k and t['pos']==w['position']==pos and w['target']==target and t['prefix']==(cases[k]['response_ids']+[50256])[:pos] and o['physical_frame_ticks']==w['ticks'] and t['mode']=='context' and t['source_proposal'] and t['applied'] and a['trace_status']!='unique','native training source/prefix/credit/physical join')
        req(w['scored']==o['eventful'] and w['mode']=='stock_observe','actual stock projector credit')
        if not w['scored']:req(w['w_before']==w['w_after'],'eventless readout changed')
        stats['scored_updates']+=int(w['scored'])
    req(stats['scored_updates']==sum(r['scored']for r in train),'complete native scored inventory')
    physical_cos={}
    for (tag,m,k),r in panels.items():
        actual=r['actual'];want=cases[k]['response_ids']+[50256] if k in held or k in cat else None
        req(r['owner_after']==(start['owner']if tag in ('stock-initial','catalog')else terminal['final_owner']) and (tag in ('stock-initial','catalog') or r['sidecar_after']==anchors[-1]['sidecar']),'actual read owner restore')
        req(len(r['ranks'])==len(r['receipts'])==actual['decision_count'],'actual free positions')
        phys=st(r['events'],'physical');clock=0 if tag in ('stock-initial','catalog')else 720
        req(len(phys)==actual['physical_ticks'] and [p['tick']for p in phys]==list(range(clock+1,clock+1+len(phys))),'actual eval clock')
        for q,rc,d in zip(r['ranks'],r['receipts'],actual['raw_decisions']):
            v=score(q);pred=int(v.argmax());req(q['eventful']==rc['eventful']==d['eventful'] and q['position']==rc['position']==d['position'],'actual decoded position')
            if q['eventful']:
                req(q['winner']==rc['argmax']==d['argmax']==pred,'actual native full vocab winner')
                if q['target']is not None:req(q['rank']==1+int((v>v[q['target']]).sum()),'actual native target rank')
        exact=(actual['decision_ids']==want and actual['learned_eos'] and actual['eventless_decisions']==0 and actual['observed_output'].strip()==cases[k]['response'])if want else None
        req(r['exact']==exact and (tag!='stock-initial' or not exact and r['ranks'][0]['eventful']),'actual name+learned EOS, initially wrong')
        if tag=='stock-initial':req(not r['scoped'],'pristine stock scope');continue
        sc=r['scoped'];sel=[x for x in st(sc,'relation_selected')if x['authority']]
        tx=st(sc,'relation_token_transport');out=st(sc,'relation_token_result');aa=st(sc,'relation_apical')
        req(len(tx)==len(out)==len(aa),'actual relation token scope')
        if tag=='catalog':req(not st(sc,'contrast_transport'),'catalog not modified by contrast')
        else:angles.extend(check_geometry(st(sc,'contrast_transport'),tx,centers,groups,mode,decl,frame['pin']))
        for t,o,a in zip(tx,out,aa):
            check_mix(t,o);windows=o['window_receipts'];pt=[tick for win in windows for tick in win['frame_ticks']]
            req(1<=len(windows)<=2 and pt==o['physical_frame_ticks'] and windows[-1]['frame_ticks']==o['decoder_frame_ticks'],'actual native recovery windows')
            rc=r['receipts'][o['pos']];req(rc['physical_frame_ticks']==pt and rc['frame_ticks']==o['decoder_frame_ticks'] and rc['windows']==windows,'independent actual distribution receipt')
            stats['recovery_windows']+=len(windows)-1
            if a['trace_status']=='unique':
                req(m=='fact' and k in held and sel and not a['onset_target_injected'],'no trace authority in withheld/negative')
                d=decl[k];fact=(tuple(d['address']),d['context']['literal'],d['operation']);req(fact in captured and a['row']==sel[0]['row']and a['trace_sha']==data_sha256(captured[fact])and a['prefix']==captured[fact][:a['pos']],'actual observed trace/prefix')
                stats['fact_authorized_onset'if a['pos']==0 else'fact_authorized_continuation']+=1
        if tag=='post-A' and r['ranks'][0]['eventful']:
            dec=st(r['events'],'decoder_component')[0];physical_cos[m,k]=unit(arr(dec['read']).astype(np.float64))
    summaries={};pair_cos={}
    for m in ('context','fact'):
        p={k:panels['post-A',m,k]for k in held}
        summaries[m]=dict(wrapper=sum(r['exact']for r in p.values()if r['split']=='held_wrapper'),inverse=sum(r['exact']for r in p.values()if r['split']=='held_inverse_combo'),pairs=sum(bool(p[f'held-0-{i}-giver']['exact']and p[f'held-1-{i}-giver']['exact'])for i in range(4)),eventless=sum(r['actual']['eventless_decisions']for r in p.values()),exact=sum(r['exact']for r in p.values()))
        pair_cos[m]=[float(physical_cos[m,f'held-0-{i}-giver']@physical_cos[m,f'held-1-{i}-giver'])for i in range(4)if (m,f'held-0-{i}-giver')in physical_cos and (m,f'held-1-{i}-giver')in physical_cos]
    req(summaries==terminal['panels'],'independent terminal held result')
    return dict(status='INDEPENDENT_Y10_A72_AUDIT_PASS',seed=seed,regime=mode,initial_anchor=ia['sha256'],frame_pin=frame['pin'],raw_sha256=h.hexdigest(),raw_bytes=Path(path).stat().st_size,typed_arrays=sum(check_nested(r)for r in rows),stats=dict(stats),train_ticks=720,eval_ticks=sum(r['actual']['physical_ticks']for r in panels.values()),captured_events=72,distinct_facts=len(captured),stable_rows=len(keys_to_row),panels=summaries,pair_read_cos=pair_cos,contrast_transports=len(angles),mean_raw_effective_context_cos=float(np.mean(angles)),score_vectors=len(outs)+sum(len(r['ranks'])for r in panels.values()),execution_permitted=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k!='terminal'},sort_keys=True))
if __name__=='__main__':main()
