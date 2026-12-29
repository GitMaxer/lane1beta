"""Independent actual cue-only mechanical evidence audit; no memory claim."""
import argparse,base64,json,itertools,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from y02_audit import req,sha,physical,check_nested,first_read,first_score,frames,eventful,winner

def audit(path):
 blob=Path(path).read_bytes();r=[json.loads(l)for l in blob.splitlines()];start,end=r[0],r[-1]
 req(start['stage']=='start'and end['stage']=='terminal'and end['status']=='COMPLETE','native terminal');req(start['seed']==2959 and end['physical_train_ticks']==40 and end['rows']==2 and not end['fact_trace_active'],'fixed native preflight')
 cases={x['key']:x for x in start['cases']};decl={x['source_id']:x for x in start['declarations']};req(len(cases)==len(decl)==54,'exact shared source inventory')
 for x in cases.values():
  if x['response'] is not None:req(len(x['response_ids'])==1 and x['response_ids'][0]not in x['prompt_ids']and x['response']not in x['prompt'],'actual withheld answer BPE')
 anchor=next(x for x in r if x['stage']=='anchor');req(anchor['clock']==40 and anchor['owner']==end['owner']and len(anchor['rows'])==2 and all(x['trace_status']=='ambiguous'for x in anchor['rows']),'native stable row and ambiguous trace')
 wr=[x for x in r if x['stage']=='scoped_ca3_write'];tr=[x for x in r if x['stage']=='scoped_native_trace'];req(len(wr)==len(tr)==4 and sum(x['admission']=='APPEND'for x in wr)==2,'four actual writes/two stable rows')
 for a,b in zip(wr,tr):req(a['source']==b['source']and a['row']==b['row']and a['training_response_content_ids']+[50256]==b['actual_training_target_ids'],'genuine actual trace write')
 p={(x['tag'],x['key'],x['mode']):x for x in r if x['stage']=='panel'};neg=[x['key']for x in start['cases']if x['split']=='negative'];inv={(tag,k,m)for tag,keys in [('cold',start['train']),('learned',start['train']+start['held']),('negative',neg)]for k in keys for m in start['modes']};req(set(p)==inv and len(p)==sum(x['stage']=='panel'for x in r)==54,'complete fixed panel')
 counts=defaultdict(Counter);arrays=0;selected={}
 for (tag,k,m),x in p.items():
  req(x['owner_after']==(start['owner']if tag=='cold'else anchor['owner']),'exact restored owner');req(len(x['ranks'])==len(x['receipts'])==1 and x['ranks'][0]['full_vocabulary_count']==50257,'actual full vocabulary one position')
  q=x['ranks'][0];b=base64.b64decode(q['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');req(sha(b)==q['score_f32_sha256']and len(a)==50257 and np.isfinite(a).all()and int(np.argmax(a))==winner(x),'native score and argmax')
  f=physical(x);req(len(f)==x['actual']['physical_ticks'],'native read clocks');arrays+=check_nested(x['events'])+check_nested(x['scoped']);c=counts[tag,m];c['cases']+=1;c['ticks']+=len(f);c['eventful']+=int(eventful(x));c['correct_onset']+=int(bool(x['expected'])and eventful(x)and winner(x)==x['expected'][0]);s=[e for e in x['scoped']if e['stage']=='relation_selected'];t=[e for e in x['scoped']if e['stage']=='relation_token_transport'];ap=[e for e in x['scoped']if e['stage']=='relation_apical'];req(t and all(not e['target_input']and not e['source_authority']for e in t),'no answer injection');req(all(e['trace_status']!='unique'and e['row']is None and not e['onset_target_injected']for e in ap),'fact trace withheld')
  c['proposals']+=int(bool(s));c['native_row_authority']+=sum(e['authority']for e in s);c['transport_applied']+=sum(e['applied']for e in t)
  if tag in ('cold','learned'):
   req(len(s)==1 and all(e['source_proposal']for e in t),'actual source proposal reaches token seam');e=s[0];req(not e['execution_permitted']and e['authority']==(tag=='learned'),'cold candidate vs learned row authority');selected[tag,k,m]=e
   req(sum(e['applied']for e in t)==(0 if m=='off'else len(t)),'actual matched context/sham transport')
  elif decl[k]['source_status']!='witnessed':req(not s and all(not e['source_proposal']and not e['applied']for e in t),'invalid cue/context no proposal or transport')
  # Conflict/missing are valid source-only queries; never confer fact authority.
  if m=='off':req(all(not e['applied']and e['native_mesh_sha']==e['transported_mesh_sha']for e in t),'exact OFF')
 contrasts={}
 for tag,keys in [('cold',start['train']),('learned',start['train']+start['held'])]:
  g=defaultdict(list)
  for k in keys:g[tuple(decl[k]['address'])].append(k)
  for m in start['modes']:
   c=Counter();details=[]
   for ks in g.values():
    for a,b in itertools.combinations(ks,2):
     x,y=p[tag,a,m],p[tag,b,m];u,v=selected[tag,a,m],selected[tag,b,m];kind='same_context'if decl[a]['context']['literal']==decl[b]['context']['literal']else'changed_context';req(u['anchor']==v['anchor']and u['row']==v['row'],'stable cue anchor/row')
     d=dict(read=first_read(x)!=first_read(y),scores=first_score(x)!=first_score(y),spikes=frames(x,'spikes')!=frames(y,'spikes'),mesh=frames(x,'mesh')!=frames(y,'mesh'),both_eventful=eventful(x)and eventful(y),matched_ticks=len(physical(x))==len(physical(y)),context=u['context']!=v['context']);c[kind+'_pairs']+=1
     for n,z in d.items():c[kind+'_'+n]+=int(z)
     details.append(dict(a=a,b=b,kind=kind,distinct=d))
   contrasts[tag,m]=dict(counts=dict(c),details=details)
 return dict(status='INDEPENDENT_NATIVE_CUE_ONLY_PREFLIGHT_PASS',raw_sha256=sha(blob),raw_bytes=len(blob),seed=2959,panels=len(p),tensor_receipts=arrays,full_score_vectors=len(p),physical_train_ticks=40,counts={'/'.join(k):dict(v)for k,v in counts.items()},contrasts={'/'.join(k):v for k,v in contrasts.items()},fact_trace_active=False,execution_permitted=False,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=audit(a.raw)
 with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2);f.write('\n')
 print(d['status'],d['panels'],d['tensor_receipts'])
