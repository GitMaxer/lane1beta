"""Independent exact P91 donor-qualification failure; no prospective panels took place."""
import argparse,gzip,hashlib,json
from pathlib import Path
DONOR='db5667b2b3ba7d8cd3c7d035d0b158a894e7911f50a64a50743df28cc8dc1b7f'
FAILED='ee42929218bd537a0d1b5a194807c386b6d8c82a22111628b98ea8d766d773af'
def need(v,m):
    if not v:raise RuntimeError(m)
def collect(p):
    h=hashlib.sha256();start=None;terminal=None;waves=[];panels=0;ln=0
    for b in gzip.open(p,'rb'):
        h.update(b);ln+=1;x=json.loads(b)
        if x.get('stage')=='start':start=x
        elif x.get('stage')=='terminal':terminal=x
        elif x.get('stage')=='panel':panels+=1
        elif 'wave'in x and 'traces'in x and 'records'in x:
            waves.append(dict(wave=x['wave'],raw_line_sha=hashlib.sha256(b).hexdigest(),record_count=len(x['records']),trace_count=len(x['traces']),scored=x['actual']['scored'],physical_ticks=x['actual']['physical_ticks'],fact_counts=x['fact_counts'],source_rows=x['source_rows']))
    return dict(raw_sha=h.hexdigest(),lines=ln,start=start,terminal=terminal,waves=waves,panel_count=panels)
def run(donor,failed,log):
    a,b=collect(donor),collect(failed);body=log.read_text()
    need(a['raw_sha']==DONOR and b['raw_sha']==FAILED and a['lines']==52 and b['lines']==7,'exact pinned complete/aborted native streams')
    need(a['start']==b['start']and a['waves']==b['waves']and len(b['waves'])==6,'exact all six prior native wave bytes')
    need(b['panel_count']==0 and b['terminal'] is None,'no fact-mode arm nor terminal release')
    need('A6-context-stock context exact 0 / 16 first 0 ticks 96' in body and 'AssertionError: P60 owner exact mismatch' in body,'actual prior stock aggregate and strict historical owner refusal')
    return dict(status='STRICT_HISTORICAL_OWNER_QUALIFICATION_FAILED',historical_owner=a['terminal']['owner'],historical_W=a['terminal']['W'],actual_failed_post_owner='NOT_EMITTED_BEFORE_ASSERTION',actual_failed_post_W='NOT_EMITTED_BEFORE_ASSERTION',historical_initial_owner_exact=True,all_6_logged_native_waves_byte_exact=True,
                training_ticks=sum(w['physical_ticks']for w in b['waves']),scored=sum(w['scored']for w in b['waves']),waves=b['waves'],donor_raw_sha=a['raw_sha'],failed_raw_sha=b['raw_sha'],failed_lines=b['lines'],failed_fact_mode_panels=b['panel_count'],stock_context_aggregate={'exact':0,'queries':16,'eventful_onset':0,'actual_ticks':96},log_sha=hashlib.sha256(log.read_bytes()).hexdigest(),semantic_claim=False,release=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('donor',type=Path);p.add_argument('failed',type=Path);p.add_argument('log',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.donor,a.failed,a.log),sort_keys=True,indent=2,allow_nan=False)+'\n')
