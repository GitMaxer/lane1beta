#!/usr/bin/env python3
"""Independent original strict factorial audit + exact same-seed initial natural parity."""
import argparse,collections,hashlib,json,sys
from pathlib import Path
from source_protocol_common import canonical,sha,require
from normalize_g13h_receipt_v2 import MARKER
import audit_g13h_factorial_native as original
from run_g13_chronology_native import signature
INITIAL='1c68280eb73ad79824ec1ec372a1684167c4b5ccc312c7461be0bcdf1ad6357d'

def records(path):
    h=hashlib.sha256();d=collections.defaultdict(list)
    with path.open('rb') as f:
        for l in f:h.update(l);r=json.loads(l);d[r['stage']].append(r)
    return h.hexdigest(),d

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--initial-raw',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h,now=records(a.raw);ih,old=records(a.initial_raw);require(ih==INITIAL and now['start'][0]['mechanical_v2']==MARKER and now['start'][0]['seed']==old['start'][0]['seed']==3669,'exact original actual initial and explicit mechanical v2 receipt-only');s,t=now['start'][0],now['terminal'][-1];previous=old['start'][0];require(all(s[k]==previous[k]for k in ('runtime','input_choice','cells','pairs','assignments','event_sources','sidecar','targets_supplied')),'same exact preregistered runtime/source/conditions')
    orig=a.out.with_suffix('.original_checks.json');argv=sys.argv;sys.argv=[argv[0],str(a.raw),'--out',str(orig)]
    try:original.main()
    finally:sys.argv=argv
    audit=json.loads(orig.read_text());prior={(x['bare'],x['cell'],x['key']):x for x in old['panel']};current={(x['bare'],x['cell'],x['key']):x for x in now['panel']};pairs=[]
    for k in sorted(set(prior)&set(current)):
        x,y=prior[k],current[k];require(signature(y)==y['parity_sha'] and signature(x)==x['parity_sha'],'actual native original and mechanical replay signatures');pairs.append(dict(source=k[2],cell=k[1],bare=k[0],exact_physical_read_score_decision=x['parity_sha']==y['parity_sha'],exact_owner=x['owner_after']==y['owner_after']and x['W_after']==y['W_after'],actual_initial_live_qualified=x['proof']['qualified'],actual_v2_live_qualified=y['proof']['qualified']))
    old_mem={x['source']:x for x in old['event_admission_write']};new_mem={x['source']:x for x in now['event_admission_write']};mem=[]
    for k in sorted(set(old_mem)&set(new_mem)):
        x,y=old_mem[k],new_mem[k];mem.append(dict(source=k,exact_actual_row_and_q_sdr_pole=x['row']==y['row']and all(x[f]==y[f]for f in ('actual_q','actual_source_sdr','actual_pole_after')),exact_observation_sha=x['observation_sha']==y['observation_sha']))
    out=dict(raw_sha256=h,terminal=t['status'],original_strict_native_audit=audit,original_strict_native_audit_sha=sha(orig.read_bytes()),same_seed_initial_baseline=pairs,same_seed_memory=mem,actual_original_initial_sha=ih,baseline_pairs=len(pairs),baseline_exact=sum(x['exact_physical_read_score_decision']for x in pairs),memory_pairs=len(mem),memory_exact=sum(x['exact_actual_row_and_q_sdr_pole']for x in mem),scope='Only receipt container representation changed. No claim independent source/seed; no output label or native learning effect. Original live refusal remains preserved.')
    out['mechanical_initial_parity']=out['baseline_pairs']==out['baseline_exact']==14 and out['memory_pairs']==out['memory_exact']==12
    a.out.write_text(canonical(out)+'\n');print(canonical(dict(terminal=t['status'],baseline_pairs=len(pairs),baseline_exact=out['baseline_exact'],memory_pairs=len(mem),memory_exact=out['memory_exact'],mechanical_initial_parity=out['mechanical_initial_parity'])))
if __name__=='__main__':main()
