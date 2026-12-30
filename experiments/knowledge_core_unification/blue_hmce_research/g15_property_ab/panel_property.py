"""Fixed teacher/evaluation roster; source module cannot access counterpart truth."""
from source_property import Source,VALUES,SYMBOLS,ROLES,CONTEXTS,parse,req
SEED=4117
VALUE_IDS=(1596,2808,5946,8454)
SYMBOL_IDS=(26210,20161,31377,37979)
STRATA=('train','heldout')
def prompt(dim,val,role,context,template):
 if (dim,template)==('A',0):return f'{context} gauge: {role} reads {val}. Name its class.'
 if (dim,template)==('B',0):return f'{context} gauge: {role} is {val}. Report its measure.'
 if (dim,template)==('A',1):return f'{context} record: {role} gauge shows {val}. Identify the class.'
 if (dim,template)==('B',1):return f'{context} record: {role} gauge marked {val}. State measured value.'
 raise ValueError('fixed observed grammar')
def inventory():
 # Hidden cross-dimensional relation, held identical relation in alternate
 # context and grammar. Role changes mapping, context does not.
 sources=[];rows=[]
 for split in STRATA:
  t=int(split=='heldout')
  for ri,role in enumerate(ROLES):
   for vi,a in enumerate(VALUES):
    bj=(vi+2*ri)%4;b=SYMBOLS[bj]
    context=CONTEXTS[(vi+ri+t)%2]
    for dim,val,response in (('A',a,b),('B',b,a)):
     s=Source(f'{split}-{dim}-{ri}-{vi}',0,prompt(dim,val,role,context,t).encode(),split,dim,t)
     f=parse(s.raw);req(f and f.dimension==dim and f.role==role and f.value==val and f.context==context and f.template==t,'observed grammar exact')
     other=SYMBOLS if dim=='A'else VALUES
     req(not any(o in s.prompt.lower()for o in other),'entire opposite label roster absent raw')
     sources.append(s);rows.append(dict(key=s.source_id,prompt=s.prompt,response=response,split=split,stratum=split,direction='A_to_B'if dim=='A'else'B_to_A',dimension=dim,role=role,context=context,value=val,variant=t,link=f'{ri}-{vi}',cross_role_ref=val))
 req(len(sources)==32 and len({s.raw for s in sources})==32,'fixed disjoint literal train/held sources')
 return tuple(sources),rows
def schedule(rows,wave):
 req(wave in (1,2,3),'fixed teacher wave')
 m={r['key']:r for r in rows if r['split']=='train'};out=[]
 for j in range(4):
  i=(j+wave)%4
  for ri in ((wave+j)%2,1-(wave+j)%2):
   for d in (('A','B')if (j+wave+ri)%2==0 else('B','A')):
    out.append(m[f'train-{d}-{ri}-{i}'])
 req(len(out)==16 and len({r['key']for r in out})==16,'each train source once wave')
 return out
