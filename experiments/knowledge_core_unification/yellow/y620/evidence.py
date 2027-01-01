"""Independent FIT-only row/target/source/prefix audit; never loads projector weights."""
import argparse,json,collections
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y466.audit import _rows

def require(v,msg):
 if not v:raise ValueError(msg)

def audit(doc,vocab_bytes):
 require(sha256(vocab_bytes).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','preregistered exact GPT-2 vocabulary asset');v=json.loads(vocab_bytes);eos=v['<|endoftext|>'];b,m,st,src,fits,held=fixture(doc['seed']);record(b,'obs-'+src[1]['id'],src[1]['id'],st[src[1]['id']]);m=m.refresh();case={z['id']:z for z in fits};pins={z['id']:QualifiedPacket.issue(m,key(z['id'])).packet.source_pin for z in src};actual={};origin=collections.Counter();proof={}
 def add(rd,ids,scope):
  require(rd['fit'] is True and rd['rollback_exact'] is True,'not actual matched FIT read');_rows(rd)
  for ident in ids:
   c=case[ident];target=v['Ġ'+c['answer']];rs=[r for r in rd['rows'] if r['id']==ident];require(rs and rs[0]['position']==0,'missing current actual first FIT row');first=rs[0];require(first['event'] and first['native_eventful'],'eventless first was not admissible')
   for r in rs:
    pos=r['position'];event=r['event'] and r['native_eventful'];terminal=False;corrective=False
    if pos==0:y=target
    elif pos==1 and first['selected']==target and event:y=eos;terminal=r['selected']==eos;corrective=not terminal
    else:continue
    k=(scope,ident,pos,r['x']['sha'],y)
    if k not in actual:
     actual[k]=dict(scope=scope,case_id=ident,phase=c['phase'],position=pos,source_pin=pins[c['source']],target=y,x=r['x'],acquired_score_sha=r['scores_sha'],actual_selected=r['selected'],actual_prefix=first['selected'] if pos==1 else None,earned_prefix=pos==1,already_native_eos=terminal,corrective_eos=corrective);origin[scope]+=1
 def panel(a):
  require(a['status']=='complete' and a['physical']['typed_receipt']['status']=='qualified_online_support' and a['panel'] is not None,'not fully qualified physical FIT panel')
  for z in a['panel']['rows']:
   ident=z['case']['id'];require(ident in case and digest(z['case'])==digest(case[ident]),'held or changed fixture in FIT evidence');a0=z['arms']['measured'];meta=a0['route']['meta'];require(meta['status']=='typed_physical_bridge' and meta['source_pin']==pins[case[ident]['source']] and meta['receipt_sha']==a['physical']['typed_receipt']['native_sha'],'evidence not actual source-qualified current measured read');add(a0['read'],[ident],'current_measured_variable')
 add(doc['A_original_baseline'],[z['id'] for z in fits[:2]],'historical_A_FIT');base=doc['fit'].get('D_joint',doc['fit']['D_committed']);add(base,[z['id'] for z in fits],'current_lexical0')
 for z in doc['sources_fit']:panel(z['attempts'][z['selected']])
 before_round=[]
 for r in doc['rounds']:
  require(r['evidence_count']==len(actual),'solver FIT evidence count not current past actual rows');before_round.append(dict(round=r['round'],rows=len(actual),evidence_sha=digest(list(actual.values()))))
  if 'original' in r:
   add(r['original']['read'],[z['id'] for z in fits],'current_lexical0')
   for z in r['replays'].values():panel(z)
 require(digest(list(actual.values()))==digest(doc['robust_evidence']),'actual FIT evidence ordered bytes/prefix/token/score mismatch');seal=doc['candidate_FIT_seal'];require(seal['fit_only'] and seal['full_native_fit_complete'] and seal['candidate_sha']==doc['fit_seal']['candidate_sha'] and doc['fit_seal']['no_held_tuning'] and seal['candidate_sha']==doc['rounds'][seal['round']]['candidate_sha'],'invalid FIT-before-held seal metadata')
 return dict(seed=doc['seed'],scope='detached actual FIT rows only; no weight or full numeric margin access',actual_evidence_rows=len(actual),scope_counts=dict(origin),actual_earned_native_eos=sum(z['already_native_eos'] for z in actual.values()),actual_corrective_next_eventful_eos=sum(z['corrective_eos'] for z in actual.values()),first_rows=sum(z['position']==0 for z in actual.values()),before_round=before_round,evidence_sha=digest(list(actual.values())),fit_only_candidate_sha=seal['candidate_sha'],held_rows_used=0,all_actual_row_bindings_exact=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('vocab',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.input.read_bytes()),a.vocab.read_bytes()),indent=2))
