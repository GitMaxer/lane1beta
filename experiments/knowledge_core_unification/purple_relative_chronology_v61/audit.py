"""Exact archive and new native P61 trace/decision diagnostics. No fit or writes."""
from __future__ import annotations
import argparse,collections,dataclasses,itertools,json,math,base64,hashlib
from pathlib import Path
import numpy as np,torch
import audit_g13h_factorial_native as don
from chronology_native_bridge import tensor
from chronology_motor_factorial import assignment,paired_inventory
from relative_path import ARMS,FAMILIES,Frame,descriptors,require,h
from run_g13_chronology_native import signature
from source_qualified_dedup import source_keys
from event_only_admission import EventLedger,inventory,qualify_event
from chronology_spiking_acquisition import source_fingerprint
from audit_g13c_native import audit_memory
from audit_g13d_native import filter_audit

ARCHIVE_SHA='82c050345d278c03586a7fd8cb43b1b2f151f31c9493df1ee7dc9721e638368c'
def raw_sha(b):return hashlib.sha256(b).hexdigest()
def typed(x):
    b=base64.b64decode(x['b64'],validate=True)
    require(raw_sha(b)==x['sha256'],'exact typed tensor SHA')
    a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape'])
    require(np.isfinite(a).all(),'finite actual tensor')
    return a
def read_rows(path):
    raw=Path(path).read_bytes();rows=[json.loads(s)for s in raw.splitlines()];return raw_sha(raw),rows
def prep_frames(panel):
    return [x for x in panel['events']if x['stage']=='physical'and x['prep']]
def axis_frame(panel,ct):
    """Use actual independently captured prep inputs, not assumed positions."""
    p=prep_frames(panel);a=panel['assignment'];stable=a['stable_event_key_shas'];current=a['current_event_key_shas']
    if panel.get('extension'):
        t=panel['extension'][0];require(t['qualified'] and t['writer']is False and t['decoder_sum_modified']is False and t['boundary_tick']==ct['tick'],'qualified actual extension boundary')
        require(len(p)==len(t['actual'])==4 and all(x['tick']==y['tick']and x['input']==y['input']for x,y in zip(p,t['actual'])),'exact independent physical input/tick join')
        f=tuple(Frame(y['tick'],y['kind'],y['identity'],y['input']['sha256'],y['role'])for y in t['actual'])
    else:
        require(len(p)==3,'two original actual source events and separate derived motor')
        roles=[stable.index(current[i])for i in [*a['physical_order'],a['motor_ordinal']]]
        f=tuple(Frame(x['tick'],'source'if i<2 else'motor',stable[roles[i]],x['input']['sha256'],'AB'[roles[i]])for i,x in enumerate(p))
    desc=descriptors(f,ct['tick'],source_sha=panel['source_sha'],authority=panel['proof']['qualified'])
    for x in p:
        for k in ('input','router','spikes','mesh','weights','final','winner'):typed(x[k])
    return f,desc
def observed_inputs(panel):
    return [x['input']['sha256']for x in prep_frames(panel)]
def owner_check(panel,ct):
    require(panel['owner_after']==ct['owner']and panel['W_after']==ct['W']and panel['ledger_after']==ct['ledger']and panel['source_fingerprint_after']==ct['source_fingerprint']and panel['parity_sha']==signature(panel)and panel['targets_supplied']==0,'actual source owner/W/ledger/raw parity')
def array_distance(a,b):
    if a is None or b is None:return None
    d=max(float(np.linalg.norm(a.astype(np.float64))),float(np.linalg.norm(b.astype(np.float64))))
    return float(np.linalg.norm(a.astype(np.float64)-b.astype(np.float64))/d) if d else None

def physical_pair(a,b):
    x,y=prep_frames(a),prep_frames(b)
    require(len(x)==len(y),'matched physical prep budget')
    out={}
    for k in ('input','router','spikes','mesh','weights','final','winner'):
        xa=[typed(z[k])for z in x];ya=[typed(z[k])for z in y]
        nz=[bool(np.count_nonzero(u)or np.count_nonzero(v))for u,v in zip(xa,ya)]
        differences=[i+1 for i,(u,v,x0,y0) in enumerate(zip(xa,ya,x,y))if nz[i]and x0[k]['sha256']!=y0[k]['sha256']]
        out[k]=dict(first_nonzero_distinct=differences[0]if differences else None,distinct_frames=differences,nonnull_frames=sum(nz),same=[z[k]['sha256']for z in x]==[z[k]['sha256']for z in y])
    return out

def pair(a,b,f,g,d,e):
    require(a['group']==b['group']and a['owner_after']==b['owner_after']and a['W_after']==b['W_after']and a['ledger_after']==b['ledger_after']and len(prep_frames(a))==len(prep_frames(b)),'actual matched physical owner and source group')
    both=f['event']and g['event'];ra=a['ranks'];rb=b['ranks']
    continuation=bool(len(ra)>1 and len(rb)>1 and ra[1]['prefix']==rb[1]['prefix']and ra[1]['eventful']and rb[1]['eventful'])
    return dict(group=a['group'],split=a['split'],left=a.get('arm',a['cell']),right=b.get('arm',b['cell']),
       source_equal=a['source_sha']==b['source_sha'],same_source_receipt=d['source_receipt_sha']==e['source_receipt_sha'],same_relative_event=d['relative_event_sha']==e['relative_event_sha'],same_relative_clock=d['relative_clock_sha']==e['relative_clock_sha'],same_bag=d['bag_sha']==e['bag_sha'],same_lags=d['relative_lag_sha']==e['relative_lag_sha'],
       physical=physical_pair(a,b),both_first_eventful=bool(both),eventful=[bool(f['event']),bool(g['event'])],
       first_read_equal=f['read_sha']==g['read_sha']if both else None,read_distance=array_distance(f['read'],g['read'])if both else None,
       full_score_equal=f['score_sha']==g['score_sha']if both else None,score_distance=array_distance(f['score'],g['score'])if both else None,
       full_winners=[int(a['receipts'][0]['argmax']),int(b['receipts'][0]['argmax'])]if both else None,
       first_winner_equal=(a['receipts'][0]['argmax']==b['receipts'][0]['argmax'])if both else None,
       free_decisions_equal=a['actual']['decision_ids']==b['actual']['decision_ids'],learned_eos=[a['actual']['learned_eos'],b['actual']['learned_eos']],
       continuation_matched=continuation,continuation_score_equal=ra[1]['score_f32_sha256']==rb[1]['score_f32_sha256']if continuation else None)

def summarize(rows):
    out={}
    for split in ['all','fit','cal','heldout']:
        z=[r for r in rows if split=='all'or r['split']==split or(split=='heldout'and r['split']=='held')]
        if not z:continue
        both=[r for r in z if r['both_first_eventful']]
        def med(k):return float(np.median([r[k]for r in both if r[k]is not None]))if any(r[k]is not None for r in both)else None
        out[split]=dict(n=len(z),groups=len({r['group']for r in z}),source_receipt_equal=sum(r['same_source_receipt']for r in z),relative_event_equal=sum(r['same_relative_event']for r in z),relative_clock_equal=sum(r['same_relative_clock']for r in z),bag_equal=sum(r['same_bag']for r in z),lags_equal=sum(r['same_lags']for r in z),both_eventful=len(both),availability_diff=sum(r['eventful'][0]!=r['eventful'][1]for r in z),read_distinct=sum(r['first_read_equal'] is False for r in both),score_distinct=sum(r['full_score_equal'] is False for r in both),winner_distinct=sum(r['first_winner_equal'] is False for r in both),free_decision_distinct=sum(not r['free_decisions_equal']for r in z),read_median_relative_l2=med('read_distance'),score_median_relative_l2=med('score_distance'),continuation_matched=sum(r['continuation_matched']for r in z),continuation_score_distinct=sum(r['continuation_score_equal'] is False for r in z),
            first_nonzero_distinct={k:dict(sorted(collections.Counter(str(r['physical'][k]['first_nonzero_distinct'])for r in z).items()))for k in ('router','spikes','mesh','input','weights','final','winner')})
    return out
def common_data(rows,reference_start=None):
    by=collections.defaultdict(list)
    for r in rows:by[r['stage']].append(r)
    require(len(by['start'])==len(by['common_observed_owner'])==len(by['terminal'])==1,'complete observed owner')
    s,ct,t=by['start'][0],by['common_observed_owner'][0],by['terminal'][0];packet=json.loads(don.PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};pairs=paired_inventory(packet);evmap={r['source']:r for r in inventory(packet)}
    require(s['targets_supplied']==t['targets_supplied']==0 and ct['W']==s['W']==t['W'] and ct['tick']==s['tick']==t['tick']and ct['owner']==t['owner'],'exact common source-only owner')
    obs={}
    for r in by['event_observation']:
        v=r['receipt'];source=evmap[r['source']];o=qualify_event(source,v['actual_ids'],v['actual_canonical'],v['actual_events'],v['start_tick'],v['end_tick'],v['owner_before'],v['owner_after'],v['W_before'],v['W_after'])
        require(o is not None and o.receipt_sha==r['receipt_sha'] and o.protected_receipt==r['protected']and o.protected_receipt['overall']and v['owner_before']==s['owner']and v['W_before']==s['W'],'independent exact native observed event sensory source')
        filter_audit(sources[source['parent_source']],source,don.INPUT_MODE,r['filter'],v['actual_events']);obs[r['source']]=o
    require(len(obs)==len(by['event_admission_write'])==12,'12 exact source observations/writes')
    if 'initial_memory'in s and 'language_unchanged'in ct:
        ledger=audit_memory(s,ct,by['event_admission_write'],obs);memory_audit='exact full donor replay'
    elif reference_start is not None:
        # Recover only exact initial source-bank field bytes, by their independent
        # recorded new-run first-writer-before SHA. Never substitute an owner or W.
        initial=reference_start['initial_memory'];first=by['event_admission_write'][0]
        require(all(raw_sha(typed(initial[k]).tobytes())==v for k,v in first['before'].items()),'archived initial source-bank bytes do not match actual new write-before hashes')
        language=first['language_unchanged']
        ledger=audit_memory(dict(s,initial_memory=initial,initial_language=language),dict(ct,language_unchanged=language),by['event_admission_write'],obs)
        memory_audit='exact full source writer replay using hash-matched pristine source-bank field bytes from immutable G13h archive; not reconstructed full owner'
    else:
        # New P61 records actual write before/after hashes, exact admitted row
        # vector/SRD and source observation. The run did not archive complete
        # pristine memory tensors, so do not claim the full donor replay.
        ledger=EventLedger();prev=None
        for r,o in zip(by['event_admission_write'],obs.values()):
            require(r['source']==o.source['source']and r['observation_sha']==o.receipt_sha and r['response_content_ids']==[] and r['stimulus_ids']==list(o.actual_retained)and np.array_equal(typed(r['actual_q']),o.actual_q.numpy())and (prev is None or r['before']==prev),'exact observed source-only write receipt chain')
            require(not r['merged']and r['n_after']==r['n_before']+1 and r['row']==r['n_before']and np.array_equal(typed(r['actual_pole_after']),typed(r['actual_q'])),'actual singleton source row write')
            ledger.register(r['row'],o);require(ledger.sha()==r['ledger_sha']and ledger.authority(r['row'],o.source['event_key'])==r['authority'],'exact source-only row authority');prev=r['after']
        require(ledger.sha()==ct['ledger']and ct['actual_rows']==12 and all(ct['source_fingerprint']['memory'][k]['sha256']==v for k,v in prev.items()),'actual common source ledger/memory final bytes')
        memory_audit='source-only recorded write chain; no complete initial bank replay'
    row_vectors={r['row']:r['actual_pole_after']for r in by['event_admission_write']}
    return by,s,ct,t,sources,pairs,ledger,row_vectors,memory_audit

def archive(path):
    digest,rows=read_rows(path);require(digest==ARCHIVE_SHA,'exact archived Blue G13h raw')
    by,s,ct,t,sources,pairs,ledger,row_vectors,memory_audit=common_data(rows)
    require(t['status']=='COMPLETE_READ_ONLY_ORDER_MOTOR_FACTORIAL','actual archive terminal')
    seen={};bare={};shift=0;ticks=0;scores=0
    for p in by['panel']:
        owner_check(p,ct);source=sources[p['key']];filter_audit(source,None,don.INPUT_MODE,p['filter'],p['events']);pr=don.qualify_panel(p,source,ledger,row_vectors);require(pr==p['proof']and pr['qualified'],'independent actual typed source/motor proof')
        ft=don.feature_panel(p);f,d=axis_frame(p,ct);shifted=tuple(dataclasses.replace(x,tick=x.tick+257)for x in f);d2=descriptors(shifted,ct['tick']+257,source_sha=p['source_sha'],authority=True)
        require(d['absolute_sha']!=d2['absolute_sha']and all(d[k]==d2[k]for k in ('relative_clock_sha','relative_event_sha','bag_sha','relative_lag_sha','source_receipt_sha')),'detached common clock origin shift gauge control');shift+=1;ticks+=ft['ticks'];scores+=ft['all_ranks']
        key=p['key']if p['bare']else(p['cell'],p['key']);dest=bare if p['bare']else seen;require(key not in dest,'unique native archive treatment key');dest[key]=(p,ft,d)
    require(len(bare)==2 and len(seen)==48,'exact archived panel denominator')
    groups=collections.defaultdict(list)
    def contrast(name,x,y):groups[name].append(pair(x[0],y[0],x[1],y[1],x[2],y[2]))
    for k,x in bare.items():contrast('bare_natural_repeat',x,seen[don.diag_source_cell(sources[k]),k])
    for a,b in pairs:
        for source in (a,b):
            k=source['source_id']
            for name,u,v in don.CONTRASTS:contrast(name,seen[u,k],seen[v,k])
        for c in don.CELLS:contrast('opposite_literal_same_cell',seen[c,a['source_id']],seen[c,b['source_id']])
    return dict(archive_raw_sha=digest,actual_panels=50,physical_ticks=ticks,full_score_arrays=scores,memory_audit=memory_audit,detached_absolute_shift_controls=shift,summary={k:summarize(v)for k,v in groups.items()},pairs=groups,scope='actual archived physical/source/read/fullscore joins; clock shift is detached relabel only, no native retiming'),seen,sources,pairs

def native(path,reference_path=None):
    reference=None;reference_rows=None
    if reference_path is not None:
        rd,reference_rows=read_rows(reference_path);require(rd==ARCHIVE_SHA,'exact archived initial source bank reference');reference=next(x for x in reference_rows if x['stage']=='start')
    digest,rows=read_rows(path);by,s,ct,t,sources,pairs,ledger,row_vectors,memory_audit=common_data(rows,reference)
    require(t['status']=='COMPLETE_READ_ONLY_RELATIVE_PATH'and t['panels']==84 and t['baseline_exact']==6,'all prospective panels and restored baseline completed')
    expected=[p[0]for p in pairs];wanted={p['source_id']for p in expected};before={};after={};seen={};ticks=0;scores=0;prep_kind=collections.defaultdict(collections.Counter)
    for p in by['panel']:
        owner_check(p,ct);src=sources[p['key']];require(p['key']in wanted and p['source_sha']==src['raw_sha']and p['assignment']==assignment(src,p['cell']),'exact fixed source/member/current diagnostic assignment');filter_audit(src,None,don.INPUT_MODE,p['filter'],p['events'])
        ft=don.feature_panel(p);f,d=axis_frame(p,ct);ticks+=ft['ticks'];scores+=ft['all_ranks']
        if p['arm']=='natural':
            pr=don.qualify_panel(p,src,ledger,row_vectors);require(pr==p['proof']and pr['qualified'],'independently qualified baseline');dest=before if p['phase']=='before'else after;key=p['key']
        else:
            require(p['phase']=='extension'and p['arm']in ARMS and d['role_path']==p['arm']and d['motor_role']=='A','exact planned four-tick path')
            req=p['extension'][0]
            for physical,step in zip(prep_frames(p),req['actual']):
                c=prep_kind[step['kind']];c['n']+=1
                for field in ('router','spikes','mesh','final','winner'):c[field+'_nonzero']+=int(np.count_nonzero(typed(physical[field]))>0)
            require(req['source_rows']==p['proof']['source_rows']and [row_vectors[i]for i in req['source_rows']]==req['current_event_poles'],'current native admitted exact rows')
            cs=p['chronology']
            side=[x for x in cs if x['stage']=='g13c_v2_source_span']
            require(len(side)==1 and side[0]['receipt']==don.v2_source_receipt(src),'exact current literal source span receipt')
            view,bpe=don.repeated_view(src,cs);require(bpe is not None and any(x['stage']=='chronology_canonical'and x['exact']for x in cs),'actual repeated full BPE and canonical literal source')
            don.decision_audit(src,cs,ledger,p['assignment']['dedup_mode'])
            selected=[x for x in cs if x['stage']=='chronology_selected'];dec=[x for x in cs if x['stage']=='chronology_decoder'];require(len(selected)==len(dec)==1 and selected[0]['qualified_source_evidence'] and selected[0]['rows']==req['source_rows']and selected[0]['selected']==req['current_event_poles']and dec[0]['modified']is False and dec[0]['actual']==dec[0]['native']and all(x['q']==dec[0]['actual']for x in p['events']if x['stage']=='decoder_component'),'actual native source and unmodified downstream q')
            keymap=dict(zip(p['assignment']['current_event_key_shas'],req['current_event_poles']));stable=p['assignment']['stable_event_key_shas'];roles={k:keymap[v]for k,v in zip('AB',stable)}
            for y in req['actual']:
                if y['kind']=='source':require(y['input']==roles[y['role']],'actual repeated genuine row pole bytes')
                elif y['kind']=='zero_control':require(not np.count_nonzero(typed(y['input'])),'explicit zero-control only')
                else:
                    v=torch.from_numpy(typed(roles['A']).copy());motor=tensor(torch.nn.functional.normalize(torch.roll(v,1,-1),p=2,dim=-1))
                    require(y['input']==motor,'exact common derived motor from admitted A')
            dest=seen;key=(p['key'],p['arm'])
        require(key not in dest,'unique native prospective panel');dest[key]=(p,ft,d)
    require(set(before)==set(after)==wanted and len(seen)==len(wanted)*12,'complete frozen source/arm matrix')
    groups=collections.defaultdict(list)
    def contrast(name,x,y):groups[name].append(pair(x[0],y[0],x[1],y[1],x[2],y[2]))
    for k in wanted:
        require(before[k][0]['parity_sha']==after[k][0]['parity_sha'],'actual source-only natural baseline exactly retained')
        contrast('baseline_repeat',before[k],after[k])
        for f in FAMILIES:
            for a,b in itertools.combinations(f,2):
                x,y=seen[k,a],seen[k,b]
                require(x[0]['source_sha']==y[0]['source_sha']and x[0]['proof']['source_rows']==y[0]['proof']['source_rows']==before[k][0]['proof']['source_rows']and x[0]['proof']['decoder']==y[0]['proof']['decoder']==before[k][0]['proof']['decoder']and x[0]['proof']['motor']==y[0]['proof']['motor'],'same actual raw source, row, motor and decoder')
                name='repeat_same_multiset'if '0'not in a else 'zero_slot_same_event_order'
                contrast(name,x,y);contrast('specific_'+a+'_'+b,x,y)
        # The structural comparisons are fixed by the predeclared path syntax,
        # not by observed scores. Same-gap shift moves both genuine events
        # relative to the fixed motor, not the global clock origin.
        for a,b in [('0AB','AB0'),('0BA','BA0')]:
            contrast('same_gap_shift_relative_to_motor',seen[k,a],seen[k,b])
        for a,b in [('0AB','A0B'),('A0B','AB0'),('0BA','B0A'),('B0A','BA0')]:
            contrast('changed_intersource_gap',seen[k,a],seen[k,b])
        for a,b in [('0AB','0BA'),('A0B','B0A'),('AB0','BA0')]:
            contrast('order_swap_fixed_zero_slot',seen[k,a],seen[k,b])
        from relative_path import arm_plan
        for arm in ARMS:
            order,i,extra=arm_plan(arm)
            if extra=='0':continue
            zero=order[:i]+'0'+order[i:]
            x,y=seen[k,arm],seen[k,zero]
            require(sum(u!=v for u,v in zip(observed_inputs(x[0]),observed_inputs(y[0])))==1,'one actual input replacement, matched role/order/slot/motor')
            contrast('genuine_repetition_vs_zero_same_slot',x,y)
    # Deterministic output order, no set-order nondeterminism.
    for v in groups.values():v.sort(key=lambda r:(r['group'],r['left'],r['right']))
    panels=[dict(key=k,arm=a,group=p['group'],split=p['split'],path=d,first_eventful=ft['event'],first_read_sha=ft['read_sha'],first_score_sha=ft['score_sha'],winner=p['receipts'][0]['argmax'] if ft['event']else None,decision_ids=p['actual']['decision_ids'],learned_eos=p['actual']['learned_eos'],physical_ticks=ft['ticks'],owner=p['owner_after'],W=p['W_after'],proof=p['proof'])for (k,a),(p,ft,d)in sorted(seen.items())]
    cross=[]
    if reference_rows is not None:
        old={(p['key'],p['cell']):p for p in reference_rows if p['stage']=='panel'and not p['bare']}
        for k,(p,ft,d)in sorted(before.items()):
            q=old[k,p['cell']];g=don.feature_panel(q)
            cross.append(dict(key=k,group=p['group'],owner_equal=p['owner_after']==q['owner_after'],source_rows_equal=p['proof']['source_rows']==q['proof']['source_rows'],source_poles_equal=p['proof']['ordered_poles']==q['proof']['ordered_poles'],motor_equal=p['proof']['motor']==q['proof']['motor'],decoder_equal=p['proof']['decoder']==q['proof']['decoder'],prep_inputs_equal=observed_inputs(p)==observed_inputs(q),read_equal=ft['read_sha']==g['read_sha']if ft['event']and g['event']else None,full_score_equal=ft['score_sha']==g['score_sha']if ft['event']and g['event']else None,first_winner_equal=p['receipts'][0]['argmax']==q['receipts'][0]['argmax']if ft['event']and g['event']else None,free_decisions_equal=p['actual']['decision_ids']==q['actual']['decision_ids']))
    return dict(raw_sha=digest,seed=s['seed'],baseline_reference_same_seed=reference is not None and reference['seed']==s['seed'],prep_kind_physiology={k:dict(v)for k,v in sorted(prep_kind.items())},cross_owner_baseline_descriptive=cross,actual_panels=84,baseline_exact=6,physical_ticks=ticks,full_score_arrays=scores,source_observation_ticks=sum(r['receipt']['end_tick']-r['receipt']['start_tick']for r in by['event_observation']),native_writes=12,language_training_ticks=0,memory_audit=memory_audit,pristine_owner=s['owner'],observed_owner=ct['owner'],native_panels=panels,summary={k:summarize(v)for k,v in sorted(groups.items())},pairs=groups,scope='actual native matched source-only read-only controls; no acquired content or inference steering promotion',release=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--native',type=Path);p.add_argument('--archive-reference',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out={}
 if a.archive:out['archive']=archive(a.archive)[0]
 if a.native:out['native']=native(a.native,a.archive_reference)
 require(out,'input archive or native')
 a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
