import json,argparse
from pathlib import Path
from collections import Counter

def fate(row):
 ids=tuple(row.get('free_ids',row.get('ids',[])));target=row.get('target');target=tuple(target) if target is not None else None;finish=row.get('finish');eos=bool(row.get('free_eos',row.get('eos',False)));correct=row.get('free_correct',row.get('correct'))
 if target is None:return ('unknown_emission' if ids else 'unknown_abstention'),ids,target
 if not ids:
  if finish=='no_mesh_event':return 'eventless_onset',ids,target
  return ('premature_eos' if eos or finish=='learned_eos' else 'silent_other'),ids,target
 if ids==target:
  return ('exact_naturally_terminated' if eos and correct is True else 'correct_content_no_eos'),ids,target
 return ('wrong_identity' if ids[0]!=target[0] else 'wrong_continuation'),ids,target

def summarize(rows):
 counts=Counter();out=Counter();correct_ids=set();expected=set();teacher_event=0;teacher_ranks=[];source=set()
 for r in rows:
  f,ids,t=fate(r);counts[f]+=1
  if r.get('source') is not None:
   assert r['source'] not in source;source.add(r['source'])
  if t is not None:expected.add(t)
  if ids:out[ids]+=1
  if f=='exact_naturally_terminated':correct_ids.add(t)
  te=r.get('teacher',{});event=te.get('event',r.get('teacher_event'));rank=te.get('target_rank',r.get('teacher_rank'))
  teacher_event+=int(event is True)
  if event is True and rank is not None:teacher_ranks.append(rank)
 return dict(total=len(rows),fates=dict(sorted(counts.items())),distinct_expected=len(expected),distinct_correct=len(correct_ids),correct_identities=[list(v) for v in sorted(correct_ids)],outputs=[dict(ids=list(v),count=n) for v,n in out.most_common()],dominance=(max(out.values())/sum(out.values()) if out else None),teacher_eventful=teacher_event,teacher_rank_le3=sum(x<=3 for x in teacher_ranks))

def evaluations(data):
 out={}
 for s,v in data['seeds'].items():
  if 'arms' in v:
   arms=v['arms'];pairs=[(name,a.get('evaluations',[])) for name,a in arms.items()]
  else:pairs=[('screen',v.get('evaluations',[]))]
  for arm,evs in pairs:
   q=[]
   for e in evs:
    groups={k:summarize(rows) for k,rows in e['groups'].items()};intersection=None
    if 'new' in groups and 'held' in groups:
     intersection=sorted(set(map(tuple,groups['new']['correct_identities']))&set(map(tuple,groups['held']['correct_identities'])))
    q.append(dict(wave=e.get('waves',e.get('wave')),groups=groups,shared_correct_train_held=intersection))
   out[f'{s}:{arm}']=q
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('paths',nargs='+',type=Path);a=p.parse_args();d={f.stem:evaluations(json.loads(f.read_text())) for f in a.paths};a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
