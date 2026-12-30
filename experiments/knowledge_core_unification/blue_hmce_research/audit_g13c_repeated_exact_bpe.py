#!/usr/bin/env python3
"""Additive G13c posttest audit: repeated exact identical full-BPE witnesses only.
Preserve strict v1/v2 runner abstention; no native retry, expansion or model tuning.
"""
import argparse,collections,hashlib,json
from pathlib import Path
from source_protocol_common import canonical,sha,require
from run_g13_chronology_native import route_observation,coverage
from chronology_transition import paired_physical_audit
from run_g13c_native import PACKET,MODES,cohorts

def repeated_view(source,sc):
 actual=[r for r in sc if r['stage']=='chronology_full_bpe'];require(actual and all(r['exact'] and r['actual_ids']==source['bpe']['ids']for r in actual),'all actual native full BPE repeats exact source IDs');require(all(r==actual[0]for r in actual),'full BPE repeated receipts byte-identical including source/mode');view=[];seen=False
 for r in sc:
  if r['stage']=='chronology_full_bpe':
   if seen:continue
   seen=True
  view.append(r)
 return view,dict(count=len(actual),actual_receipt_sha=sha(canonical(actual).encode()),original_scope_sha=sha(canonical(sc).encode()),deduplicated_exact_view_sha=sha(canonical(view).encode()))

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();rows=collections.defaultdict(dict);mt=term=phase=exp=None
 with a.raw.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='memory_admission_terminal':mt=r
   if r['stage']=='phase_terminal'and r['phase']=='base':phase=r
   if r['stage']=='expansion_gate':exp=r
   if r['stage']=='terminal':term=r
   if r['stage']=='panel'and r['arm'].startswith('base_'):rows[r['mode']][r['key']]=r
 require(term and term['status']=='COMPLETE_SOURCE_QUALIFIED_DEDUP_DIAGNOSTIC'and mt and phase and exp,'finished exact G13c actual raw');packet=json.loads(PACKET.read_text());witness,_=cohorts(packet);sources={r['source_id']:r for r in witness};require(set(rows)==set(MODES)and all(set(r)==set(sources)for r in rows.values()),'fixed base source cohorts complete');out={};obs={};scopes={m:{k:r['chronology']for k,r in v.items()}for m,v in rows.items()}
 for mode in MODES:
  obs[mode]=[];rr=[]
  for k,r in rows[mode].items():
   s=sources[k];sc=r['chronology'];vv,rec=repeated_view(s,sc);before=route_observation(s,sc,r,mt['owner'],mt['W']);after=route_observation(s,vv,r,mt['owner'],mt['W']);ledger=r['ledger_route']['qualified'];rr.append(dict(source=k,group=s['group'],split=s['split'],strict_route=before is not None,repeat_exact_view_route=after is not None,ledger_route=ledger,typed_source_evidence=r['ledger_route'].get('typed_source_evidence'),**rec))
   if before is not None:require(after is not None,'exact repeated view must not remove any previous route')
   if after is not None and ledger and mode!='order_sham':obs[mode].append(after)
  out[mode]=dict(strict_routes=sum(v['strict_route']and v['ledger_route']for v in rr),repeat_exact_routes=sum(v['repeat_exact_view_route']and v['ledger_route']for v in rr),ledger_qualified=sum(v['ledger_route']for v in rr),rows=rr)
  if mode!='order_sham':require(out[mode]['strict_routes']==phase['qualified_by_mode'][mode],'preserved frozen strict route result unchanged')
 parity={}
 for left,right in (('source_qualified','fixed_threshold'),('stock','deranged_authority')):
  phys=lambda r:[{k:v for k,v in e.items()if k!='caller'}for e in r['events']if e['stage'] in ('physical','decoder_component')];z=[]
  for k in sources:
   a0,b0=rows[left][k],rows[right][k];z.append(dict(source=k,physical_exact=phys(a0)==phys(b0),scores_exact=[x['score_f32_sha256']for x in a0['ranks']]==[x['score_f32_sha256']for x in b0['ranks']],decisions_exact=a0['actual']['decision_ids']==b0['actual']['decision_ids']))
  parity[left+'__'+right]=dict(count=len(z),summary={k:sum(r[k]for r in z)for k in ('physical_exact','scores_exact','decisions_exact')},rows=z)
 pairs=paired_physical_audit(packet['certificate'],obs['source_qualified'],rows['source_qualified'],scopes['source_qualified'],rows['order_sham'],scopes['order_sham']);qualified=[r for r in pairs if r['qualified']and r['axis']=='chronology'];result=dict(raw_sha256=h.hexdigest(),original_gate=exp,original_summary=phase['qualified_by_mode'],base_repeat_audit=out,control_parity=parity,coverage=coverage(pairs),pairs=pairs,chronology_pair_count=len(qualified),chronology_group_count=len({r['group']for r in qualified}),native_decoder_sum_same_pairs=len(qualified),first_read_different_pairs=sum(not r['first_read_equal']for r in qualified),full_score_different_pairs=sum(not r['full_score_equal']for r in qualified),physical_reverse_qualified=sum(r.get('reverse_qualified',False)for r in qualified),physical_reverse_matches_opposite_both=sum(r.get('reverse_qualified',False)and r['reverse_left']['physical']==r['right']['physical']and r['reverse_right']['physical']==r['left']['physical']for r in qualified),read_reverse_matches_opposite_both=sum(r.get('reverse_qualified',False)and r['reverse_left']['read']==r['right']['read']and r['reverse_right']['read']==r['left']['read']for r in qualified),score_reverse_matches_opposite_both=sum(r.get('reverse_qualified',False)and r['reverse_left']['score']==r['right']['score']and r['reverse_right']['score']==r['left']['score']for r in qualified),scope='posttest exact repeated full-BPE representation criterion only; all original source/row/object/physical/full score checks; strict frozen abstention unchanged, no expansion or learning claim');a.out.write_text(canonical(result)+'\n');print(canonical({k:v for k,v in result.items()if k not in ('base_repeat_audit','pairs')}));print(canonical({m:{k:v for k,v in z.items()if k!='rows'}for m,z in out.items()}))
if __name__=='__main__':main()
