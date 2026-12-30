#!/usr/bin/env python3
"""Independent additive v2 actual Pair/source timing & pre-prediction proof + original strict native audit."""
import argparse,collections,hashlib,json,sys
from pathlib import Path
from source_protocol_common import canonical,sha,require
from run_g13e_native import PACKET
import audit_g13e_native as original

def v2_lesson(r,source,case):
 p=r['actual_pair_source'];require(p is not None and p['exact'] and p['exact_native_decode']and p['phase']=='before_actual_clause_selection'and p['target_input'] is False,'actual consumed native Pair source preselection witness');require(p['source']==source['source_id']and p['source_sha']==source['raw_sha']and p['actual_pair_source_dataset'].endswith('/'+source['source_id'])and p['actual_pair_stimulus_ids']==p['actual_native_encode_ids']==case['prompt_ids']==source['bpe']['ids']and p['actual_ids_sha']==sha(canonical(case['prompt_ids']).encode()),'actual native Pair consumed stimulus/source/real encode exact');sc=r['chronology'];clean=[i for i,x in enumerate(sc)if x['stage']=='chronology_clause_cleanup'];require(clean and any(i<min(clean)and x['stage']=='chronology_full_bpe'and x['exact']and x['actual_ids']==case['prompt_ids']for i,x in enumerate(sc)),'actual full BPE exact witness before first native cleanup');
 for i,x in enumerate(sc):
  if x['stage']=='g13c_duplicate_decision'and x['source_authority']:require(any(j<i and z['stage']=='chronology_full_bpe'and z['exact']and z['actual_ids']==case['prompt_ids']for j,z in enumerate(sc)),'actual source BPE authority precedes every duplicate exception')
 logs=r['v2_source_log'];pw=[x for x in logs if x['stage']=='g13e_v2_actual_pair_source'];require(len(pw)==1 and {k:v for k,v in pw[0].items()if k!='stage'}==p,'actual Pair source witness exact duplicate receipt');guards=r['pre_prediction_guards'];pg=[x for x in logs if x['stage']=='g13e_v2_pre_prediction_guard'];require(len(guards)==len(pg)==2 and [{k:v for k,v in x.items()if k!='stage'}for x in pg]==guards and [g['route']for g in guards]==r['guards']and [g['position']for g in guards]==[0,1]and all(g['native_prediction_credit_quiescent'] and g['actual_pair_source_sha']==source['raw_sha']for g in guards) and r['pending_credit_quiescent'],'actual both prior prediction source proofs and post-writer native credit quiescence');dec=[x for x in sc if x['stage'] in ('chronology_decoder','chronology_decoder_stock')];require(len(dec)==1 and all(g['actual_teacher_q']==dec[0]['actual']and g['actual_teacher_q_sha']==g['native_decoder_receipt_sha']==dec[0]['actual']['sha256']for g in guards),'actual teacher prediction q exact unchanged native decoder receipt both positions');
 for g in guards:
  actual=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==g['position']];require(len(actual)==1 and actual[0]['q']==g['actual_teacher_q'],'actual native teacher component consumed exact guarded q before writer')
 return True

def baseline_parity(initial_path,actual_records):
 h=hashlib.sha256();old=collections.defaultdict(list)
 with initial_path.open('rb')as f:
  for l in f:h.update(l);r=json.loads(l);old[r['stage']].append(r)
 ref=json.loads(Path(__file__).with_name('G13E_3665_REFUSAL_AUDIT.json').read_text());require(h.hexdigest()==ref['raw_sha256'],'exact original initial refusal raw');a={ (r['arm'],r['key']):r for r in actual_records['panel'] if r['arm'] in ('baseline_ordered','baseline_query_last')};b={(r['arm'],r['key']):r for r in old['panel']};o=[]
 for k in sorted(set(a)&set(b)):
  x,y=a[k],b[k];o.append(dict(arm=k[0],source=k[1],signature_exact=x['parity_sha']==y['parity_sha'],physical_score_decision_exact=x['actual']==y['actual']and[x['score_f32_sha256']for x in x['ranks']]==[x['score_f32_sha256']for x in y['ranks']]))
 mem_old={r['source']:r for r in old['event_admission_write']};mem_new={r['source']:r for r in actual_records['event_admission_write']};m=[]
 for k in sorted(set(mem_old)&set(mem_new)):
  x,y=mem_old[k],mem_new[k];m.append(dict(source=k,actual_q_sdr_pole_row_exact=x['row']==y['row']and all(x[j]['sha256']==y[j]['sha256']for j in ('actual_q','actual_source_sdr','actual_pole_after')),observation_sha_exact=x['observation_sha']==y['observation_sha']))
 return dict(initial_raw_sha256=h.hexdigest(),paired_baseline=len(o),baseline_signature_exact=sum(x['signature_exact']for x in o),baseline_physical_score_decision_exact=sum(x['physical_score_decision_exact']for x in o),paired_memory=len(m),actual_memory_q_sdr_pole_row_exact=sum(x['actual_q_sdr_pole_row_exact']for x in m),observation_receipt_exact=sum(x['observation_sha_exact']for x in m),baseline_rows=o,memory_rows=m)

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--initial-raw',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();records=collections.defaultdict(list)
 with a.raw.open('rb')as f:
  for l in f:h.update(l);r=json.loads(l);records[r['stage']].append(r)
 s=records['start'][0];t=records['terminal'][-1];require(s['mechanical_v2']=='actual consumed Pair preselection BPE witness and before-prediction route guard','actual exact mechanical v2 run');packet=json.loads(PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};cases={r['key']:r for r in s['cases']};n=0
 for r in records['lesson_complete']:v2_lesson(r,sources[r['key']],cases[r['key']]);n+=1
 failed=[]
 for r in records['lesson_refused']:
  pre=r['pre_prediction_guards'];wr=r['writer_guards'];require(len(wr)<=len(pre),'native preprediction guards precede any prewriter guard');require(all(g['native_prediction_credit_quiescent']for g in pre),'actual native prior credit quiescence for accepted preprediction guards');failed.append(dict(arm=r['arm'],lesson=r['lesson'],reason=r['reason'],preprediction_guards=len(pre),prewriter_guards=len(wr),partial_native_writer_receipts=len(r['partial_writer_receipts']),credit_quiescent=r['pending_credit_quiescent'],W_unchanged=r['W_before']==r['W_after']))
 parity=baseline_parity(a.initial_raw,records);out=dict(raw_sha256=h.hexdigest(),strict_v2_teacher_lessons=n,actual_v2_preprediction_guards=2*n,refused_lessons=failed,baseline_vs_same_seed_initial=parity,terminal=t['status'])
 if t['status']=='ABSTAIN_NATIVE_PENDING_CREDIT_QUARANTINE':
  require(len(records['owner_quarantined'])==1 and not t['owner_restored'],'actual native pending credit quarantine, no force/restore');q=records['owner_quarantined'][0];require(not q['owner_restored']and 'Consume outstanding SLL prediction credit' in q['reason']and not any(x['arm']==q['arm']for x in records['arm_restored']),'actual affected owner not restored or bypassed');out['quarantine']=q;out['full_original_audit']='not completed; affected owner closed, partial actual raw only';a.out.write_text(canonical(out)+'\n');print(canonical(dict(terminal=t['status'],strict_v2_teacher_lessons=n,quarantine=q)));return
 orig=a.out.with_suffix('.original_checks.json');old=sys.argv;sys.argv=[old[0],str(a.raw),'--out',str(orig)]
 try:original.main()
 finally:sys.argv=old
 a0=json.loads(orig.read_text());out['original_native_audit']=a0;out['original_native_audit_sha']=sha(orig.read_bytes());a.out.write_text(canonical(out)+'\n');print(canonical(dict(strict_v2_teacher_lessons=n,actual_v2_preprediction_guards=2*n,refused_lessons=failed,baseline_signature_exact=parity['baseline_signature_exact'],paired_baseline=parity['paired_baseline'],actual_memory_q_sdr_pole_row_exact=parity['actual_memory_q_sdr_pole_row_exact'],paired_memory=parity['paired_memory'])))
if __name__=='__main__':main()
