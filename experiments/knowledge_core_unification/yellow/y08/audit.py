"""Independent raw receipt and causal margin math audit for Y08, no owner."""
import argparse,base64,hashlib,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from relation_audit import check_mix,typed,score as native_score
from ziwago.organism.trainer_handoff import data_sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from y02_audit import arr,check_nested

def req(v,m):
    if not v:raise RuntimeError(m)
def sha(v):return hashlib.sha256(v).hexdigest()
def st(rows,k):return [r for r in rows if r['stage']==k]
def score(r):
    b=base64.b64decode(r['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4')
    req(s.shape==(50257,) and np.isfinite(s).all() and sha(b)==r['score_f32_sha256'],'full score integrity')
    return s
def independent(x,A,b):
    # Independent numpy cyclic dual projection with same bounded iteration,
    # and conservative radial fallback. Only native actual CE and prior reads.
    x=x.astype(np.float64);A=np.asarray(A,dtype=np.float64).reshape(-1,len(x));b=np.asarray(b,dtype=np.float64)
    norm=np.linalg.norm(A,axis=1);keep=norm>1e-14
    A=A[keep]/norm[keep,None];b=b[keep]/norm[keep]
    if not len(A) or np.all(A@x>=b):return x
    z=x.copy();dual=np.zeros_like(A);fallback=True
    for _ in range(64):
        old=z.copy()
        for i,row in enumerate(A):
            trial=z+dual[i];z=trial+max(0.,b[i]-row@trial)*row;dual[i]=trial-z
        if np.linalg.norm(z-old)<1e-11 and np.maximum(b-A@z,0).max()<1e-10:
            fallback=False;break
    if fallback or np.linalg.norm(z)>np.linalg.norm(x)+1e-9 or (b-A@z).max()>1e-9:
        dot=A@x;viol=dot<b;z=x*max(0.,min(1.,np.min(b[viol]/dot[viol]) if viol.any()else 1.))
    if np.linalg.norm(z)>np.linalg.norm(x):z*=np.linalg.norm(x)/np.linalg.norm(z)
    return z.astype(np.float32)
def audit(path):
    torch.set_num_threads(1)
    h=hashlib.sha256();rows=[]
    with open(path,'rb')as f:
        for line in f:h.update(line);rows.append(json.loads(line))
    start=rows[0];terminal=rows[-1];inv=Counter(r['stage']for r in rows)
    req(start['stage']=='start'and terminal['stage']=='terminal','actual completed raw endpoints')
    req(inv['start']==inv['terminal']==1 and start['seed']==terminal.get('seed',start['seed']),'one owner')
    mode=start['regime'];seed=start['seed'];req(mode in ('stock','protect','dose')and seed in (2963,2971),'fixed prospective arm')
    if terminal['status']!='COMPLETE':return dict(status='NOT_QUALIFIED',seed=seed,regime=mode,terminal=terminal,stage_counts=inv,raw_sha256=h.hexdigest())
    cases={r['key']:r for r in start['cases']};decl={d['source_id']:d for d in start['source_declaration']}
    req(len(cases)==len(decl)==54 and terminal['train_ticks']==720 and not terminal['release_permitted'],'fixed source scope')
    for k,c in cases.items():
        if c['response'] is not None:req(c['response'].encode() not in c['prompt'].encode() and not set(c['response_ids'])&set(c['prompt_ids']),'teacher leaked into source')
    ia=st(rows,'initial_anchor')[0];req(sha(json.dumps(ia['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==ia['sha256'] and ia['body']['owner']==start['owner'],'pristine anchor')
    train=st(rows,'training');anchors=st(rows,'wave_anchor')
    req(len(train)==len(anchors)==3,'A72 waves')
    trainkeys=[k for k,c in cases.items()if c['split']=='train'];req(len(trainkeys)==24,'24 sources')
    schedule=[]
    for i,(r,a)in enumerate(zip(train,anchors),1):
        off=5*i%24;keys=trainkeys[off:]+trainkeys[:off]
        req(r['wave']==a['wave']==i and r['lessons']==keys and r['physical_ticks']==240 and r['start_tick']==240*(i-1) and r['end_tick']==a['clock']==240*i and r['expected_positions']==48 and r['scored']+r['eventless']==48 and a['fact_counts']['events']==24*i,'exact source/clock/capture schedule')
        schedule.extend(keys)
    writes=st(rows,'relation_ca3_write');native=st(rows,'ca3_write');traces=st(rows,'relation_native_trace')
    req(len(writes)==len(native)==len(traces)==72 and [w['source']for w in writes]==schedule,'actual writer/trace count')
    captured={};keys_to_row={};events=set()
    for w,n,t in zip(writes,native,traces):
        k=w['source'];c=cases[k];d=decl[k];key=tuple(w['key'])
        req(k==n['key']==t['source'] and w['row']==n['selected']==t['row'] and w['key']==d['address'] and w['context']==t['context']==d['context']['literal'],'actual native stable row/source')
        req(typed(n['q'],64)==w['q_sha'] and w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids']==c['response_ids'] and t['actual_training_target_ids']==c['response_ids']+[50256],'actual original trace payload join')
        req(t['event_id']not in events and t['fact_status']=='QUALIFIED' and t['postwrite_source_score']>=.25 and not t['bank_counts']['quarantined'],'actual fact event and native support')
        events.add(t['event_id'])
        if key in keys_to_row:req(w['admission']=='MERGE' and w['row']==keys_to_row[key],'same-key native row')
        else:req(w['admission']=='APPEND' and w['row']not in keys_to_row.values(),'new stable row');keys_to_row[key]=w['row']
        fact=(key,w['context'],w['operation']);payload=t['actual_training_target_ids']
        if fact in captured:req(captured[fact]==payload,'same training fact payload')
        captured[fact]=payload
    req(len(captured)==12 and len(keys_to_row)==8 and terminal['rows']==8 and terminal['captures']['events']==72,'actual twelve contextual slots/eight stable rows')
    req(all(a['bank_after']==b['bank_before']and a['side_after']==b['side_before']for a,b in zip(writes,writes[1:])) and writes[-1]['bank_after']==anchors[-1]['bank'],'exact staged owner bank chain')
    transports=st(rows,'relation_token_transport');outs=st(rows,'relation_token_result');writers=st(rows,'writer');ap=st(rows,'relation_apical')
    req(len(transports)==len(outs)==len(writers)==len(ap)==144,'actual teacher token inventory')
    writer_score={}
    for i,(t,o,w,a) in enumerate(zip(transports,outs,writers,ap)):
        v=check_mix(t,o);w=w['receipt'];k=schedule[i//2];pos=i%2;target=(cases[k]['response_ids']+[50256])[pos]
        req(len(o['window_receipts'])==1 and o['decoder_frame_ticks']==o['physical_frame_ticks']==o['window_receipts'][0]['frame_ticks'],'one full native training window')
        req(t['source']==k and t['pos']==w['position']==pos and w['target']==target and t['prefix']==(cases[k]['response_ids']+[50256])[:pos] and o['physical_frame_ticks']==w['ticks'] and t['mode']=='context' and t['source_proposal'] and t['applied'] and a['trace_status']!='unique','native training source/prefix/credit/physical join')
        req(w['scored']==o['eventful'],'native scoring event')
        if not w['scored']:req(w['w_before']==w['w_after'],'eventless readout changed')
        writer_score[(w['lesson_id'],pos)]=(w,np.asarray(v,dtype=np.float32))
    bank={};stats=Counter();drift=[];ratios=[];reconstruction=[]
    for r in st(rows,'margin_guard'):
        pos=0 if r['role']=='ONSET'else 1;k=(r['lesson_id'],pos)
        req(k in writer_score and r['mode']==mode,'actual teacher position')
        w,v=writer_score.pop(k);req(w['scored'] and w['target']==r['target'] and w['w_before']==r['teacher_w_before'] and w['ticks']==r['ticks'],'actual writer and guard receipt')
        req(abs(w['w_applied']-r['native_applied_norm'])<=1e-5,'actual update norm')
        x=arr(r['feature']);z=arr(r['projected']);e=-torch.softmax(torch.from_numpy(v),dim=0);e[r['target']]+=1.
        req(sha(e.numpy().tobytes())==r['native_error_sha'],'actual full-vocab native CE reconstruct')
        req(abs(r['gain']*float(np.linalg.norm(e.numpy().astype(np.float64)))*float(np.linalg.norm(z.astype(np.float64)))-r['native_update_norm'])<=2e-4*max(1.,r['native_update_norm']),'rank-one norm')
        source=r['lesson_id'].split('-',2)[2];stats[r['role']]+=1
        if pos==0:
            req(np.array_equal(x,z) and not r['records'],'ONSET exactly stock')
            bank[source]=(x.copy(),r['target']);req(len(bank)<=24,'bounded causal bank');continue
        records=r['records'];req(len(records)==len(bank),'exact historical training feature inventory')
        A=[];b=[];e=e.numpy().astype(np.float64)
        for rec,(key,(p,target))in zip(records,bank.items()):
            req(rec['source']==key and rec['target']==target and rec['feature_sha']==sha(p.tobytes()),'independent historical observed feature')
            m=rec['before'];floor=min(max(m,0.),.05);row=r['gain']*(e[target]-e[50256])*p.astype(np.float64)
            req(rec['eligible']==(m>0.) and rec['floor']==floor,'positive margin only')
            native_m=m+row@x.astype(np.float64);pred=m+row@z.astype(np.float64)
            req(abs(native_m-rec['native'])<=2e-7 and abs(pred-rec['predicted'])<=2e-7 and abs(pred-rec['after'])<=3e-5*max(1.,abs(pred)),'actual native drift arithmetic')
            if m>0.:
                A.append(row);b.append(floor-m);stats['positive']+=1
                stats['native_threat']+=int(native_m<floor-1e-6);stats['actual_floor_loss']+=int(rec['after']<floor-1e-6)
                if mode=='protect':req(rec['after']>=floor-3e-5,'protected actual margin')
            else:stats['nonpositive_unconstrained']+=1
            drift.append(abs(pred-rec['after']))
        target=independent(x,A,b);norm=float(np.linalg.norm(target.astype(np.float64)));ratio=norm/float(np.linalg.norm(x.astype(np.float64)))
        req(abs(r['math']['ratio']-ratio)<=3e-6,'candidate budget independent')
        expected=x if mode=='stock' else target if mode=='protect' else x*ratio
        req(np.max(np.abs(expected-z))<=3e-6*max(1.,np.linalg.norm(x)),'actual independent direction/control')
        ratios.append(ratio);reconstruction.append(float(np.max(np.abs(expected-z))))
    req(all(not w['scored']for w,_ in writer_score.values())and stats['ONSET']+stats['STOP']==sum(r['scored']for r in train),'complete scored guard inventory')
    panels={(r['tag'],r['mode'],r['key']):r for r in st(rows,'panel')};held=[k for k,c in cases.items()if c['split']in ('held_wrapper','held_inverse_combo')];neg=[k for k,c in cases.items()if c['split']=='negative']
    expected={('stock-initial','stock',k)for k in held}|{('post-A',m,k)for m in ('context','fact')for k in held}|{('negative','fact',k)for k in neg}
    req(set(panels)==expected and len(panels)==54 and len(st(rows,'panel'))==54,'actual 54 matched panels')
    for (tag,m,k),r in panels.items():
        actual=r['actual'];want=cases[k]['response_ids']+[50256] if k in held else None
        req(r['owner_after']==(start['owner']if tag=='stock-initial'else terminal['final_owner']) and (tag=='stock-initial' or r['sidecar_after']==anchors[-1]['sidecar']),'actual read owner restore')
        req(len(r['ranks'])==len(r['receipts'])==actual['decision_count'],'actual free positions')
        phys=st(r['events'],'physical');req(len(phys)==actual['physical_ticks'] and [p['tick']for p in phys]==list(range((0 if tag=='stock-initial'else 720)+1,(0 if tag=='stock-initial'else 720)+1+len(phys))),'actual eval clock')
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
        for t,o,a in zip(tx,out,aa):
            check_mix(t,o)
            windows=o['window_receipts'];pt=[tick for win in windows for tick in win['frame_ticks']]
            req(1<=len(windows)<=2 and pt==o['physical_frame_ticks'] and windows[-1]['frame_ticks']==o['decoder_frame_ticks'],'actual native final decoder suffix and all physical subwindows')
            idx=o['pos'];rc=r['receipts'][idx]
            req(rc['physical_frame_ticks']==pt and rc['frame_ticks']==o['decoder_frame_ticks'] and rc['windows']==windows,'independent native distribution receipt exact agreement')
            stats['recovery_windows']+=len(windows)-1
            if a['trace_status']=='unique':
                req(m=='fact' and k in held and sel and not a['onset_target_injected'],'no trace authority in withheld/negative')
                d=decl[k];fact=(tuple(d['address']),d['context']['literal'],d['operation']);req(fact in captured and a['row']==sel[0]['row'] and a['trace_sha']==data_sha256(captured[fact]) and a['prefix']==captured[fact][:a['pos']],'actual observed trace/prefix not target oracle')
                stats['fact_authorized_onset' if a['pos']==0 else 'fact_authorized_continuation']+=1
    summaries={}
    for m in ('context','fact'):
        p={k:panels['post-A',m,k]for k in held}
        summaries[m]=dict(wrapper=sum(r['exact'] for r in p.values()if r['split']=='held_wrapper'),inverse=sum(r['exact']for r in p.values()if r['split']=='held_inverse_combo'),pairs=sum(bool(p[f'held-0-{i}-giver']['exact'] and p[f'held-1-{i}-giver']['exact'])for i in range(4)),eventless=sum(r['actual']['eventless_decisions'] for r in p.values()),exact=sum(r['exact']for r in p.values()))
    req(summaries==terminal['panels'],'independent terminal held result')
    return dict(status='INDEPENDENT_Y08_A72_AUDIT_PASS',seed=seed,regime=mode,initial_anchor=ia['sha256'],raw_sha256=h.hexdigest(),raw_bytes=Path(path).stat().st_size,typed_arrays=sum(check_nested(r)for r in rows),stats=dict(stats),train_ticks=720,eval_ticks=sum(r['actual']['physical_ticks']for r in panels.values()),captured_events=72,distinct_facts=len(captured),stable_rows=len(keys_to_row),panels=summaries,mean_candidate_ratio=float(np.mean(ratios)),max_prediction_error=max(drift,default=0.),max_direction_error=max(reconstruction,default=0.),score_vectors=len(outs)+sum(len(r['ranks'])for r in panels.values()),execution_permitted=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('terminal','stage_counts')},sort_keys=True))
if __name__=='__main__':main()
