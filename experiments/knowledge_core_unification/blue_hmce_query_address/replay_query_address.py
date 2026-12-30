"""Exact archived G2 source/native query replay into isolated actual CA3 bank."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import torch
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from relation_gate import Gate,digest
from source_panel import Source
import crossed_panel as v4

def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def core_key(s):return v4.relation_key(s.raw)
def query_key(s):
 f=v4.parse(s.raw);k=core_key(s);require(f is not None and k is not None,'literal two participant source');marker=f.query_marker.text(s.raw);require(marker in ('sender','recipient','sent','received'),'literal query marker');role='sender'if marker in ('sender','sent')else 'recipient';return (k,role,'badge'if marker in ('sender','recipient')else 'identity')
class Owner:
 def __init__(self):self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=3461)
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1)
 start=None;queries={};writes=[];hash0=hashlib.sha256()
 for line in a.raw.open('rb'):
  try:r=json.loads(line)
  except json.JSONDecodeError:break
  if r['stage']=='start':start=r
  if r.get('arm')!='stock':continue
  if r['stage']=='train_query':queries[r['key']]=r;hash0.update(line)
  if r['stage']=='relation_write':writes.append(r);hash0.update(line)
 require(start and start['seed']==3433 and len(writes)==len(queries)==96,'actual full frozen stock writer source set')
 cases={r['key']:r for r in start['cases']if r['split']=='train'};sources=[];inventory=[]
 for w in writes:
  z=cases[w['source']];q=queries[w['source']]['q'];b=base64.b64decode(q['b64'],validate=True);require(sha(b)==q['sha256'],'actual selected q bytes');q=torch.nn.functional.normalize(torch.frombuffer(bytearray(b),dtype=torch.float32),dim=0);require(sha(q.numpy().tobytes())==w['query_sha'],'exact actual normalized native writer query');s=Source(z['key'],0,z['prompt'].encode(),'train',z['phase'],z['template']);require(s.digest==w['raw_sha']and all(t in z['prompt_ids']for t in w['actual_stimulus_ids']),'real source and BPE joins');sources.append(s);inventory.append((s,z,w,q))
 outcomes={}
 for label,mode,key in [('stock','stock',core_key),('relation','keyed',core_key),('relation_query','keyed',query_key),('relation_query_sham','route_sham',query_key)]:
  owner=Owner();ro=owner.dendritic_plateau_readout;logs=[];g=Gate(owner,sources,mode,logs.append,key_fn=key,parse_fn=v4.parse)
  with g.scope([s.source_id for s in sources]):
   for s,z,w,q in inventory:
    g.source_event(dict(stage='hmce_begin',source=s.source_id,raw_sha=s.digest,split=s.split,prompt_ids=z['prompt_ids'],train=True));g.source_event(dict(stage='hmce_selected',source=s.source_id))
   group=collections.defaultdict(list)
   for s,z,w,q in inventory:
    row=ReadoutBanks._imprint_ca3_pole(ro,q,w['actual_stimulus_ids'],z['response_ids'],1.);trace=ro.register_episode_trace(row,z['response_ids']+[50256]);group[row].append((s.source_id,z['response_ids'][0],repr(core_key(s)),repr(query_key(s)),trace))
  stats=dict(rows=len(group),native_trace_status=dict(collections.Counter(ro.episode_trace_status(i)for i in group)),cross_core_rows=sum(len({z[2]for z in v})>1 for v in group.values()),cross_query_rows=sum(len({z[3]for z in v})>1 for v in group.values()),teacher_conflicts=sum(len({z[1]for z in v})>1 for v in group.values()),recorded_bank=digest(ro),group=group,logs=logs)
  outcomes[label]=stats
 result=dict(archived_stock_writer_q_and_source_sha=hash0.hexdigest(),actual_normalized_q_exact=96,fixed_f_mod=1,actual_physical_ticks=0,source_inventory=[dict(source=s.source_id,raw_sha=s.digest,query_sha=w['query_sha'],stimulus_ids=w['actual_stimulus_ids']) for s,z,w,q in inventory],outcomes=outcomes)
 a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print({k:{x:y for x,y in v.items()if x not in ('group','logs')} for k,v in outcomes.items()})
if __name__=='__main__':main()
