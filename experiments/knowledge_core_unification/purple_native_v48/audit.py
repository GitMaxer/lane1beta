"""Observational V17f native first-loss audit; no model mutation."""
import argparse, base64, gzip, hashlib, json, struct, collections, math
from pathlib import Path
import numpy as np
RAW_SHA='685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0'
EOS=50256
TAGS=('A192','A-after-B96','B-before','B96')
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def decode(r):
    b=base64.b64decode(r['b64'],validate=True)
    typ={'float32':'<f4','int64':'<i8','bool':'?','int32':'<i4'}
    need(r['dtype'] in typ,'unknown tensor dtype')
    a=np.frombuffer(b,dtype=typ[r['dtype']]); need(a.size==math.prod(r['shape']) and sha(b)==r.get('sha256',r.get('raw_sha')) and np.isfinite(a).all(),'tensor bytes')
    return a,b
def native(b,n=516):
    raw=str(('torch.float32',(n,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest()
    return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw)
def scores(r):
    need(r['target'] is None,'free actual target injection')
    if not r['eventful']: return None
    b=base64.b64decode(r['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4')
    need(len(s)==50257 and np.isfinite(s).all() and sha(b)==r['score_f32_sha256'] and int(s.argmax())==r['winner'],'actual score')
    return s
def contrast(s,t):
    tmp=s.copy();tmp[t]=-np.inf;tmp[EOS]=-np.inf;c=int(tmp.argmax())
    return dict(content_rival=c,target_vs_content=float(s[t]-s[c]),target_vs_eos=float(s[t]-s[EOS]),eos_vs_content=float(s[EOS]-s[c]))
def validate_decisions(x,t):
    """Join observed ranks to actual decision ledger and exact natural completion."""
    a=x['actual'];rr=x['ranks'];ledger=a['raw_decisions'];prefix=[];silent=0
    need(rr and len(rr)==len(ledger)==a['decision_count'],'rank/decision ledger count')
    for i,(r,d) in enumerate(zip(rr,ledger)):
        need(r['position']==d['position']==i and r['prefix']==prefix,'rank prefix/position not actual trajectory')
        need(r['eventful'] is d['eventful'] and r['target'] is None,'event availability/target authority mismatch')
        need(d['vocabulary']==r['full_vocabulary_count']==50257,'vocabulary mismatch')
        if r['eventful']:
            w=r['winner'];need(type(w) is int and 0<=w<=EOS and d['argmax']==d['selected']==w and d['raw_eos']['available'] is True,'actual winner/selection mismatch')
            prefix.append(w)
            if w==EOS:need(i==len(rr)-1,'decision after EOS')
        else:
            need(i==len(rr)-1 and d['selected'] is None and d['status']=='no_mesh_event' and d['raw_eos']['available'] is False,'silent decision semantics')
            silent+=1
    need(prefix==a['decision_ids'] and silent==a['eventless_decisions'],'actual decision sequence/eventless count')
    closed=bool(prefix and prefix[-1]==EOS)
    need(a['learned_eos'] is closed and a['immediate_eos'] is (prefix==[EOS]),'closure ledger mismatch')
    if closed:need(a['finish_reason']=='learned_eos' and not silent,'EOS finish mismatch')
    if silent:need(a['finish_reason']=='no_mesh_event' and not closed,'eventless finish mismatch')
    exact=closed and prefix==[t,EOS]
    need(x['exact'] is exact and a['completed_correct'] is exact,'exact content/EOS mismatch')
def classification(x,t):
    validate_decisions(x,t)
    a=x['actual']; rr=x['ranks'];r=rr[0]
    if not r['eventful']: return 'first_unavailable'
    if r['winner']==EOS:return 'premature_eos'
    if r['winner']!=t:return 'wrong_content_closed' if a['learned_eos'] else 'wrong_content_unclosed'
    if x['exact']:return 'exact_native_eos'
    if len(rr)<2:return 'correct_content_stop_unobserved'
    need(rr[1]['prefix']==[t],'correct-prefix stop mismatch')
    if not rr[1]['eventful']:
        need(a['finish_reason']=='no_mesh_event','unavailable STOP requires actual no_mesh_event')
        return 'correct_content_stop_unavailable'
    return 'correct_content_wrong_stop'
def parse(x):
    need(x['teacher_forced'] is False and x['target_output_authority'] is False,'native free output authority')
    first=x['ranks'][0];need(first['prefix']==[],'first prefix')
    if first['eventful']:need(x['actual']['decision_ids'][0]==first['winner'],'actual winner and emitted decision join')
    s=scores(first);t=x['expected'][0];need(x['expected']==[t,EOS] and t!=EOS,'one-token donor')
    q=[z for z in x['source_receipts'] if z['stage']=='v17_source_selected'];need(len(q)==1,'source selection');q=q[0]
    src={k:sha(decode(q[k])[1]) for k in ('base','delivered','postcleanup')}
    row=q['selected_row']
    events=[z for z in x['events'] if z['stage']=='physical' and not z['prep'] and z['position']==0]
    need(events,'first physical frame')
    dc=[]
    if s is not None:
        for z in x['events']:
            if z['stage']=='decoder_component' and z['pos']==0:
                a,b=decode(z['read'])
                if native(b)==first['feature_sha256']:dc.append(z)
        need(dc,'join committed feature')
        z=dc[-1]; need(sha(decode(z['q'])[1])==src['postcleanup'],'q join')
    # Native first physical tick and any subsequent relative tick; not absolute clock.
    frames=[]
    for f in events:
        frame={'route':sorted(f['active'])}
        for k in ('input','mesh','spikes','final'):
            v=f[k]
            if isinstance(v,dict) and 'b64' in v:frame[k]=sha(decode(v)[1])
            else:frame[k]=sha(json.dumps(v,sort_keys=True,separators=(',',':')).encode())
        frames.append(frame)
    # A true EOS read on the correct observed prefix only; never compare arbitrary wrong-prefix stop reads.
    stop=None;stop_state='unobserved_correct_prefix'
    for r in x['ranks'][1:]:
        u=scores(r)
        if r['prefix']==[t]:
            need(stop_state=='unobserved_correct_prefix','duplicate correct-prefix decision')
            stop_state='correct_prefix_eventful' if u is not None else 'correct_prefix_eventless'
            if u is not None:stop={'winner':int(u.argmax()),'margin':float(u[EOS]-u[:EOS].max())}
    return dict(source=x['source_instance_sha'],category=x['category'],target=t,row=row,src=src,frames=frames,
        first_read=first['feature_sha256'],score=first['score_f32_sha256'],winner=first['winner'],state=classification(x,t),stop=stop,stop_state=stop_state,
        contrast=contrast(s,t) if s is not None else None,exact=x['exact'])
def summarize(pairs):
    sev=collections.Counter(); state=collections.Counter(); first=collections.Counter(); deltas=collections.defaultdict(list); stop=collections.Counter()
    for a,b in pairs:
        state[a['state']+' -> '+b['state']]+=1
        stop['post_'+b['stop_state']]+=1
        for k in ('base','delivered','postcleanup'):sev[k]+=a['src'][k]!=b['src'][k]
        sev['selected_row']+=a['row']!=b['row']
        # At matched first relative nonprep tick, test stages independently, not assume execution order.
        for k in ('route','input','mesh','spikes','final'):sev['first_'+k]+=a['frames'][0][k]!=b['frames'][0][k]
        sev['relative_frame_count']+=len(a['frames'])!=len(b['frames'])
        sev['read']+=a['first_read']!=b['first_read'];sev['score']+=a['score']!=b['score']
        for k in ('target_vs_content','target_vs_eos','eos_vs_content'):
            if a['contrast'] is not None and b['contrast'] is not None:deltas[k].append(b['contrast'][k]-a['contrast'][k])
        first[str(b['winner'])]+=1
        if a['stop'] is not None and b['stop'] is not None:
            stop['paired_correct_prefix_eventful']+=1
            stop['post_correct_prefix_eos']+=b['stop']['winner']==EOS
            deltas['paired_stop_margin'].append(b['stop']['margin']-a['stop']['margin'])
        elif b['stop'] is not None:stop['post_only_correct_prefix_eventful']+=1
        elif a['stop'] is not None:stop['pre_only_correct_prefix_eventful']+=1
        else:stop['neither_correct_prefix_eventful']+=1
    return dict(n=len(pairs),changed=dict(sev),state_transitions=dict(state),post_winners=dict(first),stop=dict(stop),
        deltas={k:dict(n=len(v),negative=sum(x<0 for x in v),positive=sum(x>0 for x in v),median=float(np.median(v)),minimum=min(v),maximum=max(v)) for k,v in deltas.items()})
def run(path,expected=RAW_SHA):
    h=hashlib.sha256();groups={k:{} for k in TAGS};terminal=[];teachers=collections.defaultdict(lambda:[0,0]);lines=0
    with gzip.open(path,'rb') as f:
        for line in f:
            h.update(line);lines+=1;x=json.loads(line)
            if x['stage']=='terminal':terminal.append(x)
            if x['stage']=='writer':
                r=x['receipt'];p=r['position'];need(p in (0,1) and (r['teacher_target']==EOS)==(p==1),'native teacher phase')
                q=teachers[(int(x['wave']),p)];q[0]+=1;q[1]+=bool(r['scored'])
            if x['stage']=='v17_actual_free' and x['tag'] in groups:
                r=parse(x);g=groups[x['tag']];need(r['source'] not in g,'duplicate source');g[r['source']]=r
    need(h.hexdigest()==expected and len(terminal)==1 and terminal[0]['status']=='ACTUAL_ORDINARY_A192_B96_COMPLETE' and terminal[0]['exact_original_restore'],'complete raw archive')
    res={}
    for pre,post,n in ((TAGS[0],TAGS[1],24),(TAGS[2],TAGS[3],48)):
        a,b=groups[pre],groups[post];need(len(a)==n and a.keys()==b.keys(),'paired cohort')
        pairs=[(x,b[k]) for k,x in a.items()];need(all(x['target']==y['target'] for x,y in pairs),'same target')
        res[pre+'__'+post]={'all':summarize(pairs),'lost':summarize([(x,y) for x,y in pairs if x['exact'] and not y['exact']]),'retained':summarize([(x,y) for x,y in pairs if x['exact'] and y['exact']]),'rows':pairs}
    need(len(teachers)==18 and all(x[0]==32 for x in teachers.values()),'exact teacher enrollment')
    return dict(raw_sha=expected,lines=lines,cohorts=res,teacher={f'{w}:{p}':v for (w,p),v in teachers.items()},scope='observational paired receipts only; no causal intervention or new native run',release_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    args.out.write_text(json.dumps(run(args.raw),sort_keys=True,indent=2,allow_nan=False)+'\n')
