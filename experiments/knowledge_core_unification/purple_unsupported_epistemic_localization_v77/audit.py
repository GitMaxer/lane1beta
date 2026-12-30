"""P77 read-only localization of eventful unsupported output in exact P60 A144.
No new model or target intervention. Same-owner archived evidence only.
"""
import argparse,base64,collections,gzip,hashlib,json,math,struct
from pathlib import Path
import numpy as np
RAW_SHA='db5667b2b3ba7d8cd3c7d035d0b158a894e7911f50a64a50743df28cc8dc1b7f'
E=50256
def req(v,m):
    if not v:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(z):
    b=base64.b64decode(z['b64'],validate=True)
    req(z['dtype']=='float32' and len(b)==4*math.prod(z['shape']) and sha(b)==z['sha256'] and np.isfinite(np.frombuffer(b,dtype='<f4')).all(),'exact float32 receipt')
    r=str(('torch.float32',tuple(z['shape']))).encode()+b'\0'+hashlib.sha256(b).digest()
    return b,sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(r))+r)
def one(rows,stage,field=None,value=None):
    v=[z for z in rows if z['stage']==stage and (field is None or z[field]==value)]
    req(len(v)==1,stage+' unique actual receipt')
    return v[0]
def status(a):
    reason=a['reason']
    if a['trace_status']=='unique':
        req(reason=='current_observed_fact_native_trace'and a['trace_length']>0,'qualified actual trace')
        return dict(fact_permit='CHECKPOINT_PATH_QUALIFIED',edge='OBSERVED_CHECKPOINT_PATH',lease='LIVE_READ_CHECKPOINT_PATH',prefix_status='NATIVE_TRACE_VALID')
    req(a['trace_status']=='no_authority' and a['row'] is None,'unqualified actual trace')
    if reason.startswith('fact_slot_'):
        return dict(fact_permit=reason.removeprefix('fact_slot_'),edge='NOT_REACHED',lease='ROW_SELECTION_ONLY',prefix_status='NOT_REACHED')
    if reason=='context_only_or_unqualified_source':
        return dict(fact_permit='NOT_REACHED',edge='NOT_REACHED',lease='NO_SOURCE_ROW',prefix_status='NOT_REACHED')
    if reason=='no_current_qualified_fact':
        # The pinned FactReadScope._qualified called EdgeIndex.read, but
        # exact internal FactView status is not archived; cannot infer UNKNOWN.
        return dict(fact_permit='CHECKPOINT_PATH_QUALIFIED',edge='OBSERVED_CHECK_REFUSED_EXACT_STATUS_UNASSESSED',lease='READ_SCOPE_CHECKPOINT_PATH_ONLY',prefix_status='NOT_REACHED')
    if reason=='actual_committed_prefix_mismatch_or_exhausted':
        return dict(fact_permit='CHECKPOINT_PATH_QUALIFIED',edge='OBSERVED_CHECKPOINT_PATH',lease='LIVE_READ_CHECKPOINT_PATH',prefix_status='MISMATCH_OR_EXHAUSTED')
    return dict(fact_permit='UNASSESSED',edge='UNASSESSED',lease='UNASSESSED',prefix_status='UNASSESSED')
def inspect(x):
    scoped=x['scoped'];actual=x['actual'];receipts=x['receipts'];ranks=x['ranks'];remaining=x['events']
    q=one(scoped,'relation_query_begin');sel=one(scoped,'relation_selected')
    req(q['source']==sel['source']==x['key'] and q['train']is False,'current source query')
    req(sel['object_issued']is True,'actual selected object')
    d=[z for z in scoped if z['stage']=='relation_cleanup'and z['selected_sha']==sel['selected_sha']]
    req(len(d)==1 and d[0]['authority']is sel['authority']and d[0]['row']==sel['row']and d[0]['source_proposal']is sel['source_proposal'],'selection joins actual decision')
    d=d[0]
    ev=one(remaining,'selected_query');b,nh=decode(ev['q'])
    req(ev['q']['shape']==[64] and nh==sel['selected_sha'],'selected q bytes and exact native hash')
    if sel['authority']:
        req(d['status']=='SCOPED_CANDIDATE' and type(sel['row'])is int and ev['indices']==[sel['row']] and q['receipt'] is not None,'authorized source row only')
    else:
        req(d['status']=='NO_AUTHORITY' and sel['row']is None and ev['indices']==[]and not sel['source_proposal'],'no global fallback row')
    req(len(ranks)==len(receipts)==len(actual['raw_decisions'])==2 and len(actual['decision_ids'])==2,'actual two-token complete path')
    prefix=[];positions=[];prev=None
    for i,(r,w,decision) in enumerate(zip(ranks,receipts,actual['raw_decisions'])):
        a=one(scoped,'relation_apical','pos',i);c=one(scoped,'relation_apical_cue','pos',i)
        t=one(scoped,'relation_token_transport','pos',i);z=one(scoped,'relation_token_result','pos',i)
        native_component=one(remaining,'decoder_component','pos',i)
        req(r['position']==w['position']==decision['position']==i and r['prefix']==w['prefix']==a['prefix']==t['prefix']==z['prefix']==native_component['prefix']==prefix,'actual committed prefix')
        req(a['source']==t['source']==z['source'] and (a['source']==q['source']) is sel['source_proposal'],'token source-proposal scope')
        req(a['onset_target_injected']is False and t['target_input']is False and z['target_input']is False and t['source_authority']is False,'no output authority or target injection')
        req(t['source_proposal']is sel['source_proposal']and t['applied']is sel['source_proposal'],'actual source-only transport')
        for field in ('native_mesh','transported_mesh','actual_transmitted'):
            _,hh=decode(t[field]);req(hh==t[field+'_sha'],'actual transport vector native hash')
        _,present=decode(z['actual_presented'])
        _,present2=decode(native_component['presented'])
        _,read=decode(native_component['read'])
        _,qq=decode(native_component['q'])
        req(present==present2==t['actual_transmitted_sha']and qq==sel['selected_sha']and read==r['feature_sha256'],'actual physical input and first/second SLL read join')
        if a['trace_status']=='unique':
            req(a['row']==sel['row']and c['cue_sha'] is not None and (c['onset_source_pole_only']is (i==0)) and (c['committed_predecessor_only']is (i>0)),'native authorized trace cue')
        else:req(c['cue_sha']is None and not c['onset_source_pole_only']and not c['committed_predecessor_only'],'no fact trace cue')
        req(z['clock_before']==t['clock_before']==w['tick_before'] and z['clock_after']==w['tick_after']and (prev is None or prev==w['tick_before']),'native physical decision clocks')
        req(z['physical_frame_ticks']==w['physical_frame_ticks']==list(range(w['tick_before']+1,w['tick_after']+1)),'contiguous physical ticks')
        req(len(w['windows'])==1 and w['windows'][0]['final_zonal_event']is True and r['eventful'] is True and z['eventful']is True and decision['eventful']is True,'genuine ordinary eventful read; no retry')
        scores=base64.b64decode(r['score_f32_b64'],validate=True);s=np.frombuffer(scores,dtype='<f4')
        req(len(s)==50257 and np.isfinite(s).all() and sha(scores)==r['score_f32_sha256']==z['score_f32_sha256'],'independent full-vocab native score bytes')
        req(base64.b64decode(z['score_f32_b64'],validate=True)==scores,'native result full score bytes match observer')
        win=int(s.argmax());req(win==z['raw_winner']==r['winner']==w['argmax']==decision['selected'],'actual native decoder argmax')
        rival=s.copy();rival[win]=-np.inf;comp=int(rival.argmax());margin=float(s[win]-s[comp])
        expected=x['expected'][i] if x['expected'] is not None and prefix==x['expected'][:i] else None
        target_rank=int((s>s[expected]).sum())+1 if expected is not None else None
        if expected is not None:req(r['target']==expected and r['rank']==target_rank,'separate evaluator target rank')
        physical=[f for f in remaining if f['stage']=='physical'and f['position']==i and not f['prep']]
        req([f['tick']for f in physical]==z['physical_frame_ticks'],'actual first/second physical route ticks')
        positions.append(dict(pos=i,actual_source=z['source'],prefix=list(prefix),trace_status=a['trace_status'],trace_reason=a['reason'],trace_row=a['row'],
             trace_length=a['trace_length'],**status(a),cue_sha=c['cue_sha'],transport_applied=t['applied'],transport_source_authority=t['source_authority'],
             context_sha=t['context_sha'],input_sha=present,read_sha=read,score_sha=sha(scores),tick_before=w['tick_before'],tick_after=w['tick_after'],
             route_frames=[f['active']for f in physical],
             winner=win,top2_rival=comp,top2_margin=margin,winner_minus_eos=float(s[win]-s[E]),observer_target_rank=target_rank))
        prefix.append(win);prev=w['tick_after']
    req(prefix==actual['decision_ids']and prefix[-1]==E and actual['learned_eos'] and actual['surface_ids']==prefix[:-1]and actual['eventless_decisions']==0,'native closed output')
    req(not any(z['stage']=='p60_retry_admission'for z in scoped),'P60 no retry opportunity')
    return dict(key=x['key'],split=x['split'],role=q['role'],context=q['context'],operation=q['operation'],occurrence=q['receipt'],source_key=q['key'],
        selected_row=sel['row'],selected_row_authority=sel['authority'],source_proposal=sel['source_proposal'],selected_sha=sel['selected_sha'],cleanup_status=d['status'],
        cleanup_reason=d['reason'],raw_q_sha=d['raw_q_sha'],exact=x['exact'],expected=x['expected'],output=actual['observed_output'],
        actual_decisions=prefix,positions=positions,owner=x['owner_after'],sidecar=x['sidecar_after'],physical_ticks=actual['physical_ticks'],
        native_panel_sha=sha(json.dumps(dict(actual=x['actual'],ranks=x['ranks'],receipts=x['receipts']),sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
        scoped_receipt_sha=sha(json.dumps(x['scoped'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
        physical_events_sha=sha(json.dumps(x['events'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
        physical_frame_content_sha=sha(json.dumps([e for e in x['events']if e['stage']=='physical'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
        event_content_sha=sha(json.dumps([{k:v for k,v in z.items() if not (z['stage']=='stimulus_vector' and k=='caller')}for z in x['events']],sort_keys=True,separators=(',',':'),allow_nan=False).encode()),
        caller_labels=[z.get('caller') for z in x['events']if z['stage']=='stimulus_vector'])
def dist(values):return dict(n=len(values),median=float(np.median(values))if values else None,minimum=min(values)if values else None,maximum=max(values)if values else None)
def summary(group):
    return dict(n=len(group),row_authorized=sum(z['selected_row_authority']for z in group),source_proposal=sum(z['source_proposal']for z in group),
        unique_first_trace=sum(z['positions'][0]['trace_status']=='unique'for z in group),unique_second_trace=sum(z['positions'][1]['trace_status']=='unique'for z in group),
        first_trace_reason=dict(collections.Counter(z['positions'][0]['trace_reason']for z in group)),
        second_trace_reason=dict(collections.Counter(z['positions'][1]['trace_reason']for z in group)),
        first_winners=dict(collections.Counter(str(z['positions'][0]['winner'])for z in group)),
        first_top2_margin=dist([z['positions'][0]['top2_margin']for z in group]),second_top2_margin=dist([z['positions'][1]['top2_margin']for z in group]),
        first_target_rank=dist([z['positions'][0]['observer_target_rank']for z in group if z['positions'][0]['observer_target_rank'] is not None]),
        first_read_unique=len({z['positions'][0]['read_sha']for z in group}),first_score_unique=len({z['positions'][0]['score_sha']for z in group}))
def run(raw):
    h=hashlib.sha256();n=0;groups={'ordinary':{},'candidate':{}};term=[];teachers=set()
    with gzip.open(raw,'rb')as f:
        for l in f:
            h.update(l);n+=1;x=json.loads(l)
            if x.get('stage')=='terminal':term.append(x)
            if 'records'in x and 'wave'in x:
                for z in x['records']:
                    if z.get('stage')=='relation_native_trace':
                        tr=z['actual_training_target_ids'];teachers.update(tr[:-1] if tr[-1:]==[E] else tr)
            if x.get('stage')=='panel'and x['tag']in groups:
                group=groups[x['tag']];req(x['key']not in group,'duplicate panel')
                group[x['key']]=inspect(x)
    req(h.hexdigest()==RAW_SHA and n==52 and len(term)==1 and term[0]['exact_restore'] is True,'exact archived complete P60 owner')
    a,b=groups.values();req(len(a)==len(b)==22 and a.keys()==b.keys(),'complete paired actual panel')
    diff_labels=0
    for k,x in a.items():
        y=b[k]
        req({n:v for n,v in x.items()if n not in ('physical_events_sha','caller_labels')}=={n:v for n,v in y.items()if n not in ('physical_events_sha','caller_labels')},'paired source/trace/decoder/score/physical content exact')
        req(len(x['caller_labels'])==len(y['caller_labels']),'instrumentation caller inventory')
        diff_labels+=sum(i!=j for i,j in zip(x['caller_labels'],y['caller_labels']))
        req(x['event_content_sha']==y['event_content_sha'],'only stimulus-vector instrumentation caller labels ignored')
    req(all(z['owner']==term[0]['owner']for z in a.values()),'same exact restored owner')
    req(diff_labels==48,'observed stimulus caller labels only')
    held=[z for z in a.values()if z['split']!='negative'];neg=[z for z in a.values()if z['split']=='negative']
    req(len(held)==16 and len(neg)==6 and all(z['exact'] is None and z['expected'] is None for z in neg),'negative unsupported no exact answer label')
    pairs=collections.defaultdict(list)
    for z in held:
        _,c,i,r=z['key'].split('-');pairs[(i,r)].append(z)
    pairrows=[]
    for k,g in pairs.items():
        req(len(g)==2,'complete contextual pair')
        x,y=g;xp,yp=x['positions'][0],y['positions'][0]
        pairrows.append(dict(keys=[x['key'],y['key']],split=[x['split'],y['split']],same_row=x['selected_row']==y['selected_row'],same_selected_sha=x['selected_sha']==y['selected_sha'],
            same_source_key=x['source_key']==y['source_key'],distinct_occurrence=x['occurrence']!=y['occurrence'],
            context_distinct=xp['context_sha']!=yp['context_sha'],actual_input_distinct=xp['input_sha']!=yp['input_sha'],
            read_distinct=xp['read_sha']!=yp['read_sha'],score_distinct=xp['score_sha']!=yp['score_sha'],same_winner=xp['winner']==yp['winner'],
            same_first_trace_status=xp['trace_status']==yp['trace_status'],first_trace=[xp['trace_status'],yp['trace_status']],target_distinct=x['expected'][0]!=y['expected'][0],exact=[x['exact'],y['exact']]))
    unsupported_margins=[z['positions'][0]['top2_margin']for z in neg]
    correct_margins=[z['positions'][0]['top2_margin']for z in held if z['exact']]
    wrong_margins=[z['positions'][0]['top2_margin']for z in held if not z['exact']]
    def auc(p,n):return sum(float(x>y)+.5*float(x==y)for x in p for y in n)/(len(p)*len(n))
    descriptive=dict(correct_rejected_if_threshold_above_max_unsupported=sum(x<=max(unsupported_margins)for x in correct_margins),
        unsupported_accepted_if_threshold_at_min_correct=sum(x>=min(correct_margins)for x in unsupported_margins),
        first_margin_auc_correct_vs_unsupported=auc(correct_margins,unsupported_margins),first_margin_auc_correct_vs_wrong=auc(correct_margins,wrong_margins),
        warning='single archived donor; descriptive overlap, not a calibrated threshold or independent estimate')
    return dict(raw_sha=RAW_SHA,lines=n,paired_identical=len(a),physical_event_content_identical=len(a),margin_diagnostic=descriptive,raw_event_hash_identical=sum(a[k]['physical_events_sha']==b[k]['physical_events_sha']for k in a),instrumentation_caller_label_differences=diff_labels,observed_native_positions_per_arm=2*len(a),training_content_ids=sorted(teachers),
        unsupported_winners_seen_in_training=sum(z['positions'][0]['winner']in teachers for z in neg),
        summaries={'negative_no_source_row':summary([z for z in neg if not z['selected_row_authority']]),'negative_row_only':summary([z for z in neg if z['selected_row_authority']]),
            'held_correct':summary([z for z in held if z['exact']]),'held_wrong':summary([z for z in held if not z['exact']])},
        pairs=pairrows,rows=list(a.values()),candidate_raw_event_hashes={k:z['physical_events_sha']for k,z in b.items()},release=False,scope='read-only exact archived source/selected row/trace/transport/decoder receipt localization; no causal intervention or semantic generalization')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.raw),sort_keys=True,indent=2,allow_nan=False)+'\n')
