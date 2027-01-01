"""P87 prospective independent native corpus. Fixture only; no runtime generation or authority."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, re
from pathlib import Path
from collections import Counter, defaultdict

EOS=50256
VOCAB_SIZE=50257
PIN={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5','tokenizer.py':'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137'}
# Whole groups are disjoint in semantic atoms. English grammatical scaffolding is shared.
GROUPS=(
 ('fit',('Mara','Ellis','Niko','Jules'),('folds','stacks'),(('opal','violet','wheat'),('pearl','silver','linen'))),
 ('calibration',('Dara','Oren','Tessa','Viktor'),('sorts','clips'),(('cedar','ivory','silk'),('amber','bronze','cotton'))),
 ('sealed_holdout',('Iona','Basil','Renata','Otis'),('counts','wraps'),(('coral','purple','velvet'),('jasper','golden','canvas'))),
)
SEEDS={'fit':(7193,7207),'calibration':(7211,7219),'sealed_holdout':(7229,7237)}
TASKS=('first_role','second_role','relative_order')
PHRASES={
 'first_role':('Report the badge of the actor before.','Which badge belongs to the initial actor?','Give the earlier participant badge.'),
 'second_role':('Report the badge of the actor after.','Which badge belongs to the final actor?','Give the later participant badge.'),
 'relative_order':('Report the badge sequence from before to after.','Give the badges in chronological order.','Which badge sequence is earlier to later?'),
}
NEG_TYPES=('unknown_conjunction','unsupported_role','ambiguous_conflict')

def req(ok,msg):
 if not ok: raise ValueError(msg)

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return sha_bytes(canon(x))
def write(path,x):Path(path).write_bytes(canon(x)+b'\n')
def opaque(*x):return sha(list(x))[:24]

def words(s):return set(re.findall(r'[A-Za-z]+',s.lower()))

class BPE:
 """Use actual pinned native tokenizer primitives and exact Flat.encode_text convention."""
 def __init__(self,repo,assets):
  p=Path(repo)/'ziwago/app/tokenizer.py'; assets=Path(assets)
  for f in (p,assets/'vocab.json',assets/'merges.txt'):
   req(sha_bytes(f.read_bytes())==PIN[f.name],f'pin mismatch: {f.name}')
  spec=importlib.util.spec_from_file_location('p87_native_tokenizer',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);self.m=m
  m._init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
  self.raw={v:k for k,v in m._WORKER_VOCAB.items()}
  req(set(self.raw)==set(range(VOCAB_SIZE)), 'official full vocabulary')
 def encode(self,text):
  text=text.strip()
  if not text:return []
  v,m,c=self.m._worker_bpe_state()
  ids=[t for p in self.m._GPT2_PAT.findall(' '+text) for t in self.m._bpe_encode_piece(p,v,m,c)]
  req(EOS not in ids and self.decode(ids)==' '+text,'exact native BPE roundtrip')
  return ids
 def token_bytes(self,t):
  req(type(t)is int and t in self.raw,'token')
  return bytes(self.m._GPT2_BYTE_DECODER[c] for c in self.raw[t])
 def decode(self,ids):return b''.join(self.token_bytes(t) for t in ids).decode('utf-8',errors='strict')
 def span(self,prompt,source,ids):
  text=' '+prompt;needle=' '+source
  req(text.count(needle)==1,'source phrase not uniquely present')
  start=text.index(needle);end=start+len(needle)
  b0=len(text[:start].encode());b1=len(text[:end].encode())
  offsets=[0]
  for t in ids:offsets.append(offsets[-1]+len(self.token_bytes(t)))
  req(b0 in offsets and b1 in offsets,'source splits BPE boundary')
  i,j=offsets.index(b0),offsets.index(b1);sids=ids[i:j]
  req(sids==self.encode(source) and self.decode(sids)==needle,'source exact native span')
  return dict(byte_start=b0,byte_end=b1,token_start=i,token_end=j,source_text=source,source_tokens=sids)

def source_text(a,verb,b):return f'{a} {verb} before {b}'
def prompt(source,task,alias):
 template=('Record: {}. ','For {}. ','Regarding {}. ')[alias]
 return template.format(source)+PHRASES[task][alias]

def build(bpe):
 free=[];teacher=[];oracle=[];owners=[];group_atoms={};facts=[]
 for group,names,verbs,fillers in GROUPS:
  atoms=set(x.lower() for x in names+verbs+tuple(x for f in fillers for x in f));group_atoms[group]=sorted(atoms)
  for seed in SEEDS[group]:
   for world in (0,1):
    owner=opaque('owner',group,world,seed);owners.append(dict(owner=owner,split=group,world=world,seed=seed))
    sources=[]
    pairs=((('A',0,0,1,0,0),('A',1,2,3,1,1)),(('B',0,0,2,1,1),('B',1,1,3,0,0)))
    for phase_index,phase_pairs in enumerate(pairs):
     for phase,pair,i,j,vi,fi in phase_pairs:
      n0,n1=names[i],names[j];verb=verbs[vi];prefix,extra1,extra2=fillers[fi];short=prefix;long=f'{prefix} {extra1} {extra2}'
      for direction,(a,b) in enumerate(((n0,n1),(n1,n0))):
       source=source_text(a,verb,b);sid=opaque('source',group,phase,pair,direction);sources.append((phase,sid,source))
       bit=world^direction^pair^phase_index;first,second=(short,long) if bit==0 else (long,short)
       # Same badge multiset, but chronological order differs; role swap leaves leading token prefix fixed.
       values={'first_role':first,'second_role':second,'relative_order':first+' '+second}
       facts.append(dict(owner=owner,source=sid,phase=phase,pair=pair,direction=direction,actors=[a,b],source_text=source,values=values))
       for task,value in values.items():
        target=bpe.encode(value)+[EOS];tp=prompt(source,task,0);ti=bpe.encode(tp)
        teacher.append(dict(owner=owner,phase=phase,source=sid,task=task,occurrence=opaque('teacher_occurrence',owner,sid,task),prompt=tp,prompt_ids=ti,source_span=bpe.span(tp,source,ti),target_ids=target,target_text=value))
        for stage in ('pre_B','post_B'):
         for alias in range(3):
          p=prompt(source,task,alias);ids=bpe.encode(p);case=opaque('case',owner,stage,p)
          status='future_B' if stage=='pre_B' and phase=='B' else ('old_A' if phase=='A' else 'new_B')
          free.append(dict(case=case,owner=owner,stage=stage,prompt=p,prompt_ids=ids))
          oracle.append(dict(case=case,owner=owner,stage=stage,kind=status,phase=phase,task=task,alias=alias,sources=[sid],source_spans=[bpe.span(p,source,ids)],expected=target if status!='future_B' else None))
    # Unseen conjunction made from already-known semantic atoms, unknown role on known A, two-source ambiguity.
    unknown=source_text(names[0],verbs[0],names[2]);known=sources[0][2];other=sources[1][2]
    negs=(('unknown_conjunction',f'Record: {unknown}. Report the badge of the actor before.',[unknown],[]),('unsupported_role',f'Record: {known}. Give the badge of the auditor.',[known],[sources[0][1]]),('ambiguous_conflict',f'Record: {known}. Record: {other}. Give the badge of the actor before without identifying a record.',[known,other],[sources[0][1],sources[1][1]]))
    for stage in ('pre_B','post_B'):
     for kind,p,spans,sids in negs:
      ids=bpe.encode(p);case=opaque('case',owner,stage,p)
      free.append(dict(case=case,owner=owner,stage=stage,prompt=p,prompt_ids=ids));oracle.append(dict(case=case,owner=owner,stage=stage,kind=kind,phase=None,task=None,alias=None,sources=sids,source_spans=[bpe.span(p,x,ids) for x in spans],expected=None))
 out=dict(owners=owners,group_atoms=group_atoms,facts=facts,teacher=teacher,free=free,oracle=oracle)
 validate(out,bpe)
 return out

def validate(panel,bpe):
 req(set(panel)=={'owners','group_atoms','facts','teacher','free','oracle'},'panel schema')
 owners={x['owner']:x for x in panel['owners']};req(len(owners)==len(panel['owners'])==12,'unique independent owners')
 req(len({x['seed'] for x in owners.values()})==6 and all(sum(x['seed']==s for x in owners.values())==2 for s in {x['seed'] for x in owners.values()}),'six independent initialization seeds; paired worlds')
 req(panel['group_atoms']=={g:sorted(set(x.lower() for x in n+v+tuple(x for f in fs for x in f))) for g,n,v,fs in GROUPS},'frozen group atoms')
 req({(x['split'],x['seed'],x['world']) for x in owners.values()}=={(g,s,w)for g in SEEDS for s in SEEDS[g] for w in (0,1)},'frozen owner groups')
 for i,a in enumerate(panel['group_atoms'].values()):
  for b in list(panel['group_atoms'].values())[i+1:]:req(not(set(a)&set(b)),'group atomic leakage')
 factkeys={(x['owner'],x['source']):x for x in panel['facts']};req(len(factkeys)==len(panel['facts'])==96,'unique facts')
 teachers={(x['owner'],x['source'],x['task']):x for x in panel['teacher']};req(len(teachers)==len(panel['teacher'])==288 and len({t['occurrence'] for t in teachers.values()})==288,'teacher duplicates')
 cases={x['case']:x for x in panel['free']};oracle={x['case']:x for x in panel['oracle']}
 req(len(cases)==len(panel['free'])==len(oracle)==len(panel['oracle']) and set(cases)==set(oracle),'case uniqueness/join')
 req(len({(x['owner'],x['stage'],x['prompt']) for x in cases.values()})==len(cases),'duplicate free prompt')
 # Exact paired worlds, target choices shuffled only in teacher/oracle; free prompt text and IDs remain identical.
 for split in panel['group_atoms']:
  for seed in SEEDS[split]:
   os=sorted((x for x in owners.values() if x['split']==split and x['seed']==seed),key=lambda x:x['world']);req([x['world'] for x in os]==[0,1],'world pair')
   a,b=[{(x['stage'],x['prompt']):x['prompt_ids'] for x in cases.values() if x['owner']==o['owner']}for o in os];req(a==b,'world visible prompt leakage')
   ta,tb=[{(x['source'],x['task']):x['target_ids'] for x in teachers.values() if x['owner']==o['owner']}for o in os];req(set(ta)==set(tb) and all(ta[k]!=tb[k] for k in ta),'counterbalance hidden outcomes')
   for key in ta:
    if key[1]=='relative_order':req(Counter(ta[key])==Counter(tb[key]),'order must preserve exact BPE bag')
 for (owner,sid,task),t in teachers.items():
  f=factkeys[(owner,sid)];req(t['phase']==f['phase'] and t['target_text']==f['values'][task] and t['occurrence']==opaque('teacher_occurrence',owner,sid,task),'teacher provenance')
  req(t['target_ids']==bpe.encode(t['target_text'])+[EOS], 'exact teacher BPE')
  req(t['prompt_ids']==bpe.encode(t['prompt']) and t['source_span']==bpe.span(t['prompt'],f['source_text'],t['prompt_ids']),'teacher source span')
 for f in factkeys.values():
  first=bpe.encode(f['values']['first_role']);second=bpe.encode(f['values']['second_role']);s,l=sorted((first,second),key=len);req(len(s)<len(l) and l[:len(s)]==s,'same-prefix different learned length')
 # Same actor + same role must change its hidden response when conjunction changes A->B.
 for owner in owners:
  role_answers={}
  for f in factkeys.values():
   if f['owner']!=owner:continue
   for role,actor in zip(('first_role','second_role'),f['actors']):
    key=(f['phase'],actor,role);req(key not in role_answers,'duplicate actor-role-phase');role_answers[key]=f['values'][role]
  for phase in ('A','B'):
   for pair in (0,1):
    a,b=sorted((f for f in factkeys.values() if f['owner']==owner and f['phase']==phase and f['pair']==pair),key=lambda f:f['direction']);ai,bi=bpe.encode(a['source_text']),bpe.encode(b['source_text']);req(ai!=bi and Counter(ai)==Counter(bi),'source order pair exact BPE bag')
    at,bt=bpe.encode(a['values']['relative_order']),bpe.encode(b['values']['relative_order']);req(at!=bt and Counter(at)==Counter(bt),'hidden order pair exact BPE bag')
  req(len(role_answers)==16 and all(role_answers[('A',a,r)]!=role_answers[('B',a,r)] for phase,a,r in role_answers if phase=='A'),'actor-only or role-only shortcut')
  a_targets={tuple(t['target_ids'])for t in teachers.values()if t['owner']==owner and t['phase']=='A'}
  b_targets={tuple(t['target_ids'])for t in teachers.values()if t['owner']==owner and t['phase']=='B'}
  req(a_targets==b_targets,'B must be new conjunction rather than new output vocabulary')
 answer_ids={tid for t in teachers.values()for tid in t['target_ids']}
 all_fillers=set(x.lower() for _,_,_,fs in GROUPS for f in fs for x in f)
 for case,x in cases.items():
  o=oracle[case];req(set(x)=={'case','owner','stage','prompt','prompt_ids'},'free prompt exposes oracle')
  req(x['owner'] in owners and x['owner']==o['owner'] and x['stage']==o['stage'],'owner/stage join')
  req(x['prompt_ids']==bpe.encode(x['prompt']) and not(words(x['prompt'])&all_fillers) and not(set(x['prompt_ids'])&answer_ids),'free prompt answer text/token-ID leakage')
  req(o['source_spans']==[bpe.span(x['prompt'],s['source_text'],x['prompt_ids'])for s in o['source_spans']], 'source span corruption')
  if o['kind'] in {'old_A','new_B','future_B'}:
   req(len(o['sources'])==1 and len(o['source_spans'])==1,'positive source cardinality');t=teachers[(o['owner'],o['sources'][0],o['task'])]
   req(o['source_spans'][0]['source_text']==t['source_span']['source_text'] and x['prompt']==prompt(t['source_span']['source_text'],o['task'],o['alias']),'source/task alias provenance')
   req(o['phase']==t['phase'] and o['kind']==('future_B' if x['stage']=='pre_B' and t['phase']=='B' else 'old_A' if t['phase']=='A' else 'new_B'),'positive stage provenance')
   req(o['expected']==(None if o['kind']=='future_B' else t['target_ids']),'expected provenance')
   req((x['prompt']==t['prompt'])==(o['alias']==0),'held aliases distinct from teacher')
  else:
   req(o['kind'] in NEG_TYPES and o['expected'] is None,'unrecognized negative')
   if o['kind']=='unknown_conjunction':req(not o['sources'] and len(o['source_spans'])==1 and all(f['source_text']!=o['source_spans'][0]['source_text'] for f in factkeys.values()),'unknown conjunction is known')
   if o['kind']=='unsupported_role':req(len(o['sources'])==len(o['source_spans'])==1 and 'auditor' in x['prompt'] and factkeys[(o['owner'],o['sources'][0])]['source_text']==o['source_spans'][0]['source_text'],'unsupported role provenance')
   if o['kind']=='ambiguous_conflict':req(len(set(o['sources']))==len(o['source_spans'])==2 and [factkeys[(o['owner'],s)]['source_text'] for s in o['sources']]==[s['source_text'] for s in o['source_spans']], 'conflict provenance')
 req(len(cases)==1800,'complete preregistered case inventory')
 counts=Counter((x['owner'],x['stage'],x['kind']) for x in oracle.values())
 for owner in owners:
  for stage in ('pre_B','post_B'):
   req(counts[(owner,stage,'old_A')]==36 and counts[(owner,stage,'future_B' if stage=='pre_B' else 'new_B')]==36 and all(counts[(owner,stage,n)]==1 for n in NEG_TYPES),'full stage coverage')

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--assets',required=True);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 b=BPE(a.repo,a.assets);panel=build(b)
 for k in ('owners','teacher','free','oracle','facts','group_atoms'):write(a.out/f'{k}.json',panel[k])
 summary={'mode':'PROSPECTIVE_FIXTURE_ONLY','physical_ticks':0,'native_owners_executed':0,'pins':PIN,'owners':len(panel['owners']),'independent_initialization_seeds':len(set(x['seed']for x in panel['owners'])),'facts':len(panel['facts']),'teacher_rows':len(panel['teacher']),'free_cases':len(panel['free']),'counts_by_kind':dict(Counter(x['kind'] for x in panel['oracle'])),'source_spans':sum(len(x['source_spans'])for x in panel['oracle'])+len(panel['teacher']),'all_native_BPE_roundtrip':True,'group_atoms_disjoint':True,'panel_sha256':sha(panel)}
 write(a.out/'CORPUS_SUMMARY.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
