import json,sys,collections,gzip
from pathlib import Path
w=Path(__file__).parent;out={}
for seed in (2293,):
 ref=None
 for arm in ('raw','surface','family'):
  tag=f'{seed}-{arm}';n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));assert n[-1]['status']=='complete' and n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
  t=[z for z in n if z['stage']=='train'];assert len(t)==3 and all(len(z['schedule'])==12 and len(z['credits'])==24 and z['updates']==sum(c['updated']for c in z['credits'])for z in t)
  s=n[0];sig=(s['owner'],s['cases'],s['source_fit'],[z['schedule']for z in t]);assert ref is None or sig==ref;ref=sig
  assert sum(z['stage']=='state_restore'and z['exact']for z in n)==2
  ids={z['key']:z['ids']for z in s['cases']};addresses=[];imprints=[x for z in t for x in z['imprints']]
  def audit_addr(a):
   assert a['n']==3*len(set(a['raw_ids']))
   if a['replacement']is not None:
    assert a['source']is not None and a['anchor']in a['raw_ids'] and a['anchor']in a['source']['span'] and a['raw_ids'].count(a['anchor'])==1 and a['replacement']==(['source_family',a['source']['base']]if arm=='family'else ['source_surface',a['source']['word']]) and 0<=a['replacement_bit']<2048 and arm!='raw'
   else:assert a['replacement_bit']is None
  for x in imprints:
   audit_addr(x['stimulus']);audit_addr(x['response']);assert x['response']['source']is None and x['response']['replacement']is None
  for z in t:
   for p in z['preps']:
    for a in p['addresses']:audit_addr(a);addresses.append(a)
  rr=[z for z in n if z['stage']=='free'];assert len(rr)==32
  panels={}
  for lab in ('initial','after_training'):
   q=[z for z in rr if z['label']==lab];assert len(q)==16
   g=collections.defaultdict(list);support=0;addr_support=0
   for z in q:
    assert z['row']['full_rank'][0]['full_vocabulary_count']==50257 and all(p['raw_ids']==ids[z['case']]for p in z['preps'])
    g[z['row']['pair'].rsplit('-',1)[0]].append(z);p=z['preps'][0]
    support+=bool(p['source'])
    for a in p['addresses']:audit_addr(a)
    addr_support+=any(a['anchor']is not None for a in p['addresses'])
   panels[lab]={'source':support,'address_support':addr_support,'metrics':{k:{'available':sum(x['row']['full_rank'][0]['eventful']for x in v),'exact':sum(x['row']['exact_eos']for x in v),'n':len(v)}for k,v in g.items()}}
  bit_by_key=collections.defaultdict(set)
  for a in addresses+[x['stimulus']for x in imprints]+[a for z in rr for p in z['preps']for a in p['addresses']]:
   if a['replacement']is not None:bit_by_key[tuple(a['replacement'])].add(a['replacement_bit'])
  assert all(len(v)==1 for v in bit_by_key.values())
  out[tag]={'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in rr),'train_ticks':sum(z['ticks']for z in t),'updates':sum(z['updates']for z in t),'panels':panels,'train_address_calls':len(addresses),'train_address_anchor':sum(a['anchor']is not None for a in addresses),'imprints':len(imprints),'imprint_support':sum(x['stimulus']['anchor']is not None for x in imprints),'imprint_merges':sum(x['rows_before']==x['rows_after']for x in imprints),'pole_rows':n[-1]['pole_rows'],'stable_replacement_bits':{str(k):list(v)for k,v in bit_by_key.items()},'guard':(w/f'{tag}-guard.log').read_text()}
# Actual cross-arm final read, sparse address and learned state receipts.
for seed in (2293,):
 base=list(map(json.loads,gzip.open(w/f'{seed}-raw-main.jsonl.gz','rt')));base_rows=[z for z in base if z['stage']=='free'and z['label']=='after_training'];base_imp=[x for z in base if z['stage']=='train'for x in z['imprints']]
 for arm in ('surface','family'):
  n=list(map(json.loads,gzip.open(w/f'{seed}-{arm}-main.jsonl.gz','rt')));q=[z for z in n if z['stage']=='free'and z['label']=='after_training'];imp=[x for z in n if z['stage']=='train'for x in z['imprints']]
  assert len(base_rows)==len(q)==16 and all(x['case']==y['case']for x,y in zip(base_rows,q))
  fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
  out[f'{seed}-{arm}']['cross_raw_control']={'same_decision':sum(x['row']['decision_ids']==y['row']['decision_ids']for x,y in zip(base_rows,q)),'same_full_raw':sum(all(x['row'][k]==y['row'][k] for k in fields)for x,y in zip(base_rows,q)),'same_poles':sum(x['preps'][0]['poles']==y['preps'][0]['poles']for x,y in zip(base_rows,q)),'same_chosen_cue':sum(x['preps'][0]['chosen_sha']==y['preps'][0]['chosen_sha']for x,y in zip(base_rows,q)),'W_exact':base[-1]['owner']['W']==n[-1]['owner']['W'],'bank_exact':base[-1]['owner']['bank']==n[-1]['owner']['bank'],'aligned_imprints':len(list(zip(base_imp,imp))),'same_dense_imprint_query':sum(x['stimulus']['raw_ids']==y['stimulus']['raw_ids']and x['dense_query']==y['dense_query']for x,y in zip(base_imp,imp)),'same_response_address':sum(x['response']['raw_ids']==y['response']['raw_ids']and x['response']['sha']==y['response']['sha']for x,y in zip(base_imp,imp))}
print(json.dumps(out,indent=2))
