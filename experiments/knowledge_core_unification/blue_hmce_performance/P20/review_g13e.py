#!/usr/bin/env python3
"""Independent static G13e design and actual donor G13d motor/marker provenance review."""
import argparse,ast,collections,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;PERF=HERE.parent;RESEARCH=PERF.parent/'blue_hmce_research';ROOT=HERE.parents[3]
sys.path.insert(0,str(PERF/'P11'))
from audit_v14_stock import req,sha,canon,tensor,ASCII_BPE
RAW_SHA='743179a785a232748b9368ccb2df44e452a4f18c2588e2c4f5973f200f86768e'
PRE_SHA='0a7bca0a942e7e26f9f96969f219529724e1ef328c239af736742089f3743000'
def inv(packet,vocab):
 rows=packet['rows'];bpe=ASCII_BPE(vocab);by={};markers=[];refs=collections.defaultdict(set)
 for x in rows:
  g=x['group'];bits=tuple(x['bits']);o,t,q=bits;raw=x['raw'].encode();req(sha(raw)==x['raw_sha'] and bpe.encode(raw)==x['bpe']['ids'],'actual independent exact source BPE')
  p=x['query']['marker'];req(raw[p['start']:p['end']].decode()==p['literal']==('first'if q==0 else'last'),'exact literal marker span')
  req((g,o,t,q)not in by,'unique paired source coordinates');by[g,o,t,q]=x
  for e in x['events']:
   cr=e['span']['literal'].encode();req(raw[e['span']['start']:e['span']['end']]==cr and bpe.encode(cr)==e['standalone_expected_bpe']['ids'],'exact standalone event BPE')
   refs[x['split']].update(y['ref']['literal']for y in e['participants'].values())
  lab=x['events'][0 if q==0 else 1]['label'];req(raw[lab['start']:lab['end']].decode()==lab['literal'],'actual visible label source span')
  ids=bpe.encode(lab['literal'].encode());req(len(ids)==1 and ids[0]in x['bpe']['ids'],'actual visible singleton teacher already in source; not hidden')
 req(len(by)==48 and not refs['fit']&refs['cal'] and not refs['fit']&refs['heldout'] and not refs['cal']&refs['heldout'],'exact source-only split ref disjoint')
 # Each paired marker contrast has same two literal events and changes only marker bytes.
 for g in range(6):
  for o in (0,1):
   for t in (0,1):
    a=by[g,o,t,0];b=by[g,o,t,1];p=a['query']['marker'];q=b['query']['marker'];aa=a['raw'].encode();bb=b['raw'].encode()
    req(aa[:p['start']]==bb[:q['start']] and aa[p['end']:]==bb[q['end']:] and [x['standalone_expected_bpe']['ids']for x in a['events']]==[x['standalone_expected_bpe']['ids']for x in b['events']],'exact same ordered event BPE; only literal marker')
    markers.append(dict(group=g,order=o,template=t,first=a['source_id'],last=b['source_id'],marker_ids_first=p['ids'],marker_ids_last=q['ids'],different_target=a['events'][0]['label']['literal']!=b['events'][1]['label']['literal']))
 train=[by[g,o,0,0]for g in range(4)for o in (0,1)];held_grammar=[by[g,o,1,0]for g in range(4)for o in (0,1)];held_group=[by[g,o,0,0]for g in (4,5)for o in (0,1)];held_both=[by[g,o,1,0]for g in (4,5)for o in (0,1)]
 cnt=collections.Counter(x['events'][0]['label']['literal']for x in train);req(set(cnt.values())=={2},'balanced visible labels (48 lessons=6 repeats)')
 return by,dict(query_marker_pairs=markers,train_sources=[x['source_id']for x in train],train_visible_label_counts=dict(cnt),held_template=[x['source_id']for x in held_grammar],held_ref_group=[x['source_id']for x in held_group],held_both=[x['source_id']for x in held_both],source_refs={k:sorted(v)for k,v in refs.items()},labels_are_visible=True)
def donor(raw,by):
 h=hashlib.sha256();start=None;terminal=None;pan={}
 for line in raw.open('rb'):
  h.update(line);r=json.loads(line)
  if r['stage']=='start':start=r
  elif r['stage']=='panel' and r['arm']=='full_descriptive':pan[r['key']]=r
  elif r['stage']=='terminal':terminal=r
 req(h.hexdigest()==RAW_SHA and terminal['status']=='COMPLETE_MIXED_SOURCE_AUTHORITY_DIAGNOSTIC' and terminal['source_train_ticks']==0 and terminal['release_permitted'] is False,'exact completed G13d source-only donor')
 req(terminal['owner']==start['owner'] and terminal['W']==start['W'] and terminal['tick']==start['tick'],'actual exact pristine restore')
 t=terminal['summary']['full_descriptive'];req(all(t[k]==12 for k in ('full_typed_observations','actual_rows','writes','qualified_routes','fully_typed_routes')) and t['ambiguous_rows']==0 and len(pan)==12,'predeclared full_descriptive authority selected; unmatched combined treatment')
 expected={by[g,o,0,0]['source_id']for g in range(6)for o in (0,1)};req(set(pan)==expected,'actual G13d donor panel query-first only, no marker comparison')
 prep={}
 for k,p in pan.items():
  req(p['qualified_route'] is True and p['ledger_route']['typed_source_evidence'] is True and p['W_after']==start['W'],'actual typed qualified source route, W unchanged')
  e=[x for x in p['chronology']if x['stage']=='chronology_actual_prep_step'];d=[x for x in p['chronology']if x['stage']=='chronology_decoder'];z=[x for x in p['chronology']if x['stage']=='chronology_prepared'];sel=[x for x in p['chronology']if x['stage']=='chronology_selected']
  req(len(e)==3 and len(d)==len(z)==len(sel)==1 and z[0]['qualified'] is True and d[0]['modified'] is False,'three actual native prep inputs, stock decoder sum')
  vals=[torch.from_numpy(np.frombuffer(tensor(x['actual_input']),dtype='<f4').copy())for x in e]
  motor=torch.nn.functional.normalize(torch.roll(vals[1],1,dims=-1),p=2,dim=-1)
  req(torch.equal(motor,vals[2]),'exact actual native motor derived from last physical pole')
  frames=[x for x in p['events']if x['stage']=='physical'and x['prep']];req(len(frames)==3 and [x['input']['sha256']for x in frames]==[x['actual_input']['sha256']for x in e],'actual physical 3 prep sequence bytes')
  req([x['actual_input']['sha256']for x in e[:2]]==[x['sha256']for x in sel[0]['selected']],'actual first two prep equal live selected source row objects')
  prep[k]=dict(input_hashes=[x['actual_input']['sha256']for x in e],motor_hash=e[2]['actual_input']['sha256'],decoder_hash=d[0]['actual']['sha256'],row_order=sel[0]['rows'])
 pairs=[]
 for g in range(6):
  a,b=(by[g,o,0,0]['source_id']for o in (0,1));x,y=prep[a],prep[b]
  req(x['input_hashes'][:2]==y['input_hashes'][:2][::-1] and x['decoder_hash']==y['decoder_hash'] and x['motor_hash']!=y['motor_hash'],'actual donor AB/BA swapped event prep and distinct derived motor, exact decoder sum')
  pairs.append(dict(group=g,AB=a,BA=b,event_inputs_reverse_exact=True,decoder_sum_exact=True,motor_changed=True,AB_inputs=x['input_hashes'],BA_inputs=y['input_hashes']))
 return dict(raw_sha=RAW_SHA,chosen_mode='full_descriptive',matched_full_sham=False,all_source_authority_pass=True,actual_donor_query_first_only=True,motor_pair_witness=pairs,actual_marker_effect_observed=False)
def static_review():
 f=ROOT/'ziwago/organism/flat.py';s=f.read_text();tree=ast.parse(s);fn=next(x for x in ast.walk(tree)if isinstance(x,ast.FunctionDef)and x.name=='_train_wave_with_neuromodulator_reward')
 text=ast.get_source_segment(s,fn)
 req('learn_spiking = "spiking" in selected_modules'in text and 'learn_dendritic = "dendritic" in selected_modules'in text and 'learn_hippocampus = "hippocampus" in selected_modules'in text and 'hippocampal_learning_override=learn_hippocampus'in text and 'cortical_learning=bool(learn_spiking)'in text and 'if learn_dendritic else'in text,'exact inspected native module policy')
 req('spiking_mesh_vector_encoder_applied_delta_norm_sum'in text and 'spiking_temporal_encoder_applied_delta_norm_sum'in text and 'synaptic_mesh_update_norm_sum'in text,'native spiking includes other learning beyond projector')
 prep=next(x for x in ast.walk(tree)if isinstance(x,ast.FunctionDef)and x.name=='_prepare_language_query');p=ast.get_source_segment(s,prep);req('prompt_concepts = self._language_concept_labels(self.encode_text(prompt))'in p and 'concepts=prompt_concepts'in p,'actual prompt concepts path may carry query marker, no erasure assumption')
 seq=next(x for x in ast.walk(tree)if isinstance(x,ast.FunctionDef)and x.name=='_prepare_language_sequence');z=ast.get_source_segment(s,seq);req('motor = F.normalize(torch.roll(poles[-1], shifts=1, dims=-1), p=2, dim=-1)'in z,'actual native order-dependent derived motor')
 return dict(flat_source_sha=sha(f.read_bytes()),training_ast_sha=sha(ast.dump(fn,include_attributes=False).encode()),spiking_only_not_projector_only=True,actual_native_concepts_from_full_prompt=True,motor_derived_from_last_pole=True,scope='static native call-site inspection, actual future source-memory mutation must be rechecked before/after each lesson')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);pre=RESEARCH/'G13E_AUTHORITY_CHOICE_PREREG.md';req(sha(pre.read_bytes())==PRE_SHA,'exact predeclared source authority hierarchy')
 path=RESEARCH/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json';by,design=inv(json.loads(path.read_text()),a.vocab);d=dict(preregistered_sha=PRE_SHA,source_packet_sha=sha(path.read_bytes()),source_design=design,actual_donor=donor(a.raw,by),static=static_review(),native_owner_created=False,activation=False);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print('marker pairs',len(design['query_marker_pairs']),'actual donor motor pairs',len(d['actual_donor']['motor_pair_witness']))
