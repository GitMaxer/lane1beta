"""P55: target-blind, read-only recovery opportunity audit and prospective fail-closed gate."""
from dataclasses import dataclass
import argparse, collections, gzip, hashlib, json
from pathlib import Path
RAW_SHA='685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0'
TAGS=('A192','A-after-B96','B-before','B96')
def need(ok,msg):
    if not ok: raise ValueError(msg)
@dataclass(frozen=True)
class Boundary:
    observed_prefix_len:int
    prior_native_event:bool
    stream_open:bool
    current_event:bool
    ordinary_window_seen:bool
    used_windows:int
    cap:int
@dataclass(frozen=True)
class Authority:
    row:str
    lease:str
    fact:str
    edge:str
    same_source:bool
def boundary_status(b):
    if any(type(v)is not bool for v in (b.prior_native_event,b.stream_open,b.current_event,b.ordinary_window_seen)):return 'INVALID_LEDGER'
    if type(b.observed_prefix_len) is not int or type(b.used_windows) is not int or type(b.cap) is not int or b.cap<0 or b.used_windows<0 or b.used_windows>b.cap:return 'INVALID_LEDGER'
    if not b.stream_open or b.observed_prefix_len<1 or not b.prior_native_event:return 'NO_OPEN_OBSERVED_CONTINUATION'
    if not b.ordinary_window_seen:return 'NO_ORDINARY_WINDOW'
    if b.current_event:return 'ALREADY_EVENTFUL'
    if b.used_windows>=b.cap:return 'CAP_EXHAUSTED'
    return 'EVENTLESS_OPPORTUNITY'
def admission(b,a):
    status=boundary_status(b)
    if status!='EVENTLESS_OPPORTUNITY':return status
    if a.same_source is not True:return 'SOURCE_MISMATCH'
    if a.row!='CURRENT':return 'ROW_'+a.row
    # Current lease, independent fact and observed edge are categorical,
    # not inferred from row identity, hash or confidence.
    for value,required,name in ((a.lease,'CURRENT','LEASE'),(a.fact,'QUALIFIED','FACT'),(a.edge,'OBSERVED','EDGE')):
        if value!=required:return name+'_'+value
    return 'ADMIT_ONE_EXISTING_RETRY'
def request_retry(b,validate_authority):
    # Revalidate live evidence only on a lawful eventless boundary.
    status=boundary_status(b)
    return status if status!='EVENTLESS_OPPORTUNITY' else admission(b,validate_authority())
def native_retry_admission(b,observed_mask,awake,validate_authority):
    # Must run INSIDE the existing recovery loop at the ordinary-window boundary;
    # invoking _present_language_window a second time would start another onset.
    if observed_mask is not True:return 'NO_OBSERVED_NATIVE_MASK'
    if awake is not True:return 'OWNER_NOT_AWAKE_OR_UNASSESSED'
    return request_retry(b,validate_authority)
def row_oracle_projection(b,a):
    status=boundary_status(b)
    if status!='EVENTLESS_OPPORTUNITY':return status
    if a.same_source is not True:return 'SOURCE_MISMATCH'
    return 'ROW_ONLY_OPPORTUNITY' if a.row=='CURRENT' else 'ROW_'+a.row
def inspect(x):
    """Only recorded source, prefix progression and native event windows; no expected/target/token ID semantics."""
    need(x['teacher_forced'] is False and x['target_output_authority'] is False,'free-only')
    actual=x['actual'];receipts=x['receipts'];ranks=x['ranks'];ledger=actual['raw_decisions'];prefix=[]
    need(len(receipts)==len(ranks)==len(ledger)==actual['decision_count'] and len(receipts) in (1,2),'receipt inventory')
    selected=[r for r in x['source_receipts'] if r['stage']=='v17_source_selected'];need(len(selected)==1,'source selection')
    q=selected[0];ph=[r for r in x['source_receipts'] if r['stage']=='v17_token_physical'];ctx=[r for r in x['source_receipts'] if r['stage']=='v17_actual_apical_context'];need(len(ph)==len(ctx)==len(receipts),'native context receipt inventory')
    rec=actual['declared_recovery'];cap=rec['extra_windows_per_silent_token_cap'];need(type(cap)is int and cap==1 and rec['enabled'] is True,'actual cap')
    used=extra_ticks=0
    for i,(r,z,d,p,c) in enumerate(zip(receipts,ranks,ledger,ph,ctx)):
        need(r['position']==z['position']==d['position']==p['position']==i and r['prefix']==z['prefix']==p['prefix']==prefix,'actual native prefix path')
        need(r['eventful'] is z['eventful'] is d['eventful'] is p['eventful'] and z['target'] is None,'event receipt')
        if i:need(receipts[i-1]['tick_after']==r['tick_before'],'adjacent decision clock')
        windows=r['windows'];need(1<=len(windows)<=cap+1,'bounded windows')
        ticks=[];prev=r['tick_before']
        for j,w in enumerate(windows):
            need(w['tick_before']==prev and 1<=w['actual_ticks']<=4 and w['frame_ticks']==list(range(prev+1,w['tick_after']+1)) and len(w['frame_ticks'])==w['actual_ticks'],'physical window clock')
            need(j==len(windows)-1 or w['final_zonal_event'] is False,'no retry after event')
            ticks+=w['frame_ticks'];prev=w['tick_after']
            if j:used+=1;extra_ticks+=w['actual_ticks']
        need(ticks==r['physical_frame_ticks'] and prev==r['tick_after'] and windows[-1]['frame_ticks']==r['frame_ticks']==p['ticks'] and windows[-1]['final_zonal_event'] is r['eventful'],'exact aggregate window join')
        need(p['source_sha']==q['source_sha'] and p['source_instance_sha']==q['source_instance_sha'] and p['cue_sha']==q['cue_sha'],'current source association')
        need(c['row']==p['live_row']==q['selected_row'],'same actual row')
        if r['eventful']:
            need(d['selected']==r['argmax']==z['winner'] and d['raw_eos']['available'] is True,'native decision')
            prefix.append(d['selected'])
        else:
            need(i==len(receipts)-1 and d['selected'] is None and d['status']=='no_mesh_event' and actual['finish_reason']=='no_mesh_event','actual absence')
    need(prefix==actual['decision_ids'] and used==rec['extra_windows_used'] and extra_ticks==rec['extra_ticks_used'],'physical recovery accounting')
    if len(receipts)==1:
        return dict(tag=x['tag'],source=x['source_instance_sha'],before='NO_OBSERVED_SECOND_WINDOW',row_projection='NO_OBSERVED_SECOND_WINDOW',final='NO_OBSERVED_SECOND_WINDOW',recovered=False,second_present=False)
    r=receipts[1];p=ph[1];c=ctx[1];w=r['windows'];need(receipts[0]['eventful'] and len(r['prefix'])==1,'actual open continuation')
    current_row=q['selected_row'] is not None and q['live_row_receipt_sha'] is not None and c['status']=='unique' and c['reason']=='actual_current_eligible_row' and q['foreign_fallback'] is False
    # A recorded lease digest is not a live revalidation or fact/edge permit.
    a=Authority('CURRENT' if current_row else 'UNKNOWN','UNASSESSED','UNASSESSED','UNASSESSED',True)
    before=Boundary(1,True,True,w[0]['final_zonal_event'],True,0,cap)
    final=Boundary(1,True,True,w[-1]['final_zonal_event'],True,len(w)-1,cap)
    return dict(tag=x['tag'],source=x['source_instance_sha'],before=admission(before,a),row_projection=row_oracle_projection(before,a),
        final=admission(final,a),recovered=len(w)>1 and w[-1]['final_zonal_event'],second_present=True,window_events=[v['final_zonal_event'] for v in w],
        actual_ticks=[v['actual_ticks'] for v in w])
def evaluate(x,row):
    """Held labels ONLY after immutable target-free gate result."""
    return dict(row,first_correct=x['actual']['decision_ids'][:1]==x['expected'][:1],exact=x['exact'])
def summary(rows):
    c=collections.Counter();proj=collections.Counter()
    for r in rows:
        c[r['before']]+=1
        proj[r['row_projection']]+=1
    loose=[r for r in rows if r['row_projection']=='ROW_ONLY_OPPORTUNITY']
    all_silent=[r for r in rows if r.get('window_events',[True])[0] is False]
    return dict(n=len(rows),before=dict(c),row_projection=dict(proj),all_ordinary_second_eventless=len(all_silent),
        actual_recovered=sum(r['recovered'] for r in all_silent),actual_recovered_exact=sum(r['recovered'] and r['exact'] for r in all_silent),
        row_only_wrong_first=sum(not r['first_correct'] for r in loose),row_only_correct_first=sum(r['first_correct'] for r in loose),
        row_only_actual_recovered=sum(r['recovered'] for r in loose),row_only_actual_exact=sum(r['exact'] for r in loose),
        final_cap_exhausted=sum(r['final']=='CAP_EXHAUSTED' for r in rows),
        final_exhausted_correct_prefix=sum(r['final']=='CAP_EXHAUSTED' and r['first_correct'] for r in rows))
def run(path):
    h=hashlib.sha256();rows=[];terms=[];n=0
    with gzip.open(path,'rb')as f:
        for l in f:
            n+=1;h.update(l);x=json.loads(l)
            if x['stage']=='terminal':terms.append(x)
            if x['stage']=='v17_actual_free' and x['tag'] in TAGS:
                row=inspect(x);rows.append(evaluate(x,row))
    need(h.hexdigest()==RAW_SHA and len(terms)==1 and terms[0]['status']=='ACTUAL_ORDINARY_A192_B96_COMPLETE' and terms[0]['exact_original_restore'],'exact native archive')
    need(len(rows)==144 and len({(r['tag'],r['source']) for r in rows})==144,'exact complete inventory')
    return dict(raw_sha=RAW_SHA,lines=n,all=summary(rows),terminal=summary([r for r in rows if r['tag'] in ('A-after-B96','B96')]),cohorts={tag:summary([r for r in rows if r['tag']==tag])for tag in TAGS},rows=rows,release=False,scope='read-only archived target-free eligibility; fact/edge/live lease unassessed; no new native action')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.raw),indent=2,sort_keys=True)+'\n')
