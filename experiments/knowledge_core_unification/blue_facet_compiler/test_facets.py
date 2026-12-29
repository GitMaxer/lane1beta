"""Fresh annotated source chart; no answer inventory or teacher target."""
import argparse,dataclasses,json
from collections import Counter,defaultdict
from pathlib import Path
from facet_compiler import base,TypedObservation,FacetCompiler
NAMES=tuple(n.encode()for n in ('Élodie','Иван','山田','Noor','Asha','Marta','Zél','Omar'))
FACETS=('identity','badge_color')
FACTS=(
 lambda g,r:g+b' passed a card to '+r+b'.',
 lambda g,r:b'A card travelled from '+g+b' toward '+r+b'.',
 lambda g,r:r+b' was handed a card by '+g+b'.',
 lambda g,r:b'After taking a card, '+r+b' nodded to '+g+b'.',
)
Q=(
 ((b' Who passed the card?',b' Who got the card?'),(b' What badge did the giver wear?',b' What badge did the receiver wear?')),
 ((b' Name the sender.',b' Name the recipient.'),(b' State the sender badge color.',b' State the recipient badge color.')),
 ((b' Identify origin!',b' Identify destination!'),(b' Identify origin badge hue!',b' Identify destination badge hue!')),
)
def obs(sid,group,f,q,a,i,j,role,facet):
 g,r=NAMES[i],NAMES[j];fact=FACTS[f](g,r);raw=fact+Q[q][facet][role]
 return TypedObservation(base._obs(sid,group,raw,len(fact),(('giver',g),('receiver',r)),base.ROLES[role]),FACETS[facet])
def fixture():
 train=[];tests=[]
 for f in range(3):
  for i in range(8):
   for r in range(2):
    for k in range(2):train.append(obs(f'obs-{f}-{i}-{r}-{k}',f'independent-{f}-{i}',f,f,0,i,(i+3)%8,r,k))
 for f in range(4):
  for q in range(3):
   for i in range(0,8,2):
    for d in range(2):
     for r in range(2):
      for k in range(2):
       category='withheld'if f==3 else 'known'if f==q else 'recombined'
       o=obs(f'{category}-{f}-{q}-{i}-{d}-{r}-{k}','hold',f,q,0,i+d,i+1-d,r,k)
       tests.append((category,o))
 return train,tests
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 train,tests=fixture();base.req(not {x.observation.raw for x in train}&{x.observation.raw for _,x in tests},'source disjoint')
 m=FacetCompiler(train);B=base.BPE(a.repo/'ziwago/app/tokenizer.py',a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt')
 hist=defaultdict(Counter);raw=[];valid=0;multitoken=0
 for cat,x in tests:
  o=x.observation;r={'category':cat,'raw':o.raw,'expected_facet':x.facet,'expected_role':o.requested_role,'arms':{}}
  for mode in ('whole','compose'):
   c=m.compile(o.raw,mode);good=c['status']=='candidate' and c['facet']==x.facet and base.same(c,o)
   outcome=('correct'if good else 'wrong')if c['status']=='candidate'and cat!='withheld' else 'false_accept'if c['status']=='candidate' else 'abstain'
   hist[cat][mode+':'+outcome]+=1;r['arms'][mode]=dict(candidate=c,outcome=outcome)
   if mode=='compose'and good:
    b=m.bind(B,o.source_id,0,o.raw,B.encode(o.raw),c);base.req(not b['authority']and not b['execution_permitted'] and b['facet']==x.facet,'candidate BPE typed interface')
    valid+=1;multitoken+=sum(len(s['token_ids'])>1 for s in b['occurrences']);r['bpe']=b
  raw.append(r)
 o=tests[0][1].observation;c=m.compile(o.raw);ids=B.encode(o.raw)
 for candidate,tt in ((dict(c,facet='foreign'),ids),(c,ids[::-1]),(c,ids[:-1])):
  try:m.bind(B,o.source_id,0,o.raw,tt,candidate)
  except ValueError:pass
  else:raise AssertionError('changed facet or IDs accepted')
 x=train[0];bad=TypedObservation(dataclasses.replace(x.observation,source_id='independent-contradiction',group='independent-conflict'),FACETS[1])
 base.req(FacetCompiler(train+[bad]).compile(x.observation.raw)['status']=='conflict','conflicting typed labels refused')
 base.req(FacetCompiler([x,x]).compile(x.observation.raw)['status']!='candidate','duplicate group cannot qualify')
 # Unknown query and unknown/multirole fact cases; never authority.
 neg=[]
 for i in range(0,8,2):
  g,r=NAMES[i:i+2]
  for kind,b in (('unknown-query',FACTS[0](g,r)+b' Ask the favorite drink.'),('negation',g+b' did not pass a card to '+r+b'.'+Q[0][0][0]),('unknown-person',FACTS[0](b'Qxz',r)+Q[0][0][0]),('ambiguous',g+b' or '+NAMES[(i+3)%8]+b' passed a card to '+r+b'.'+Q[0][0][0]),('repeated',FACTS[0](g,g)+Q[0][0][0])):
   z=m.compile(b);base.req(z['status']!='candidate' and not z['authority'],'unsupported source admitted');neg.append(dict(kind=kind,raw=b,result=z))
 out={'status':'TYPED_SOURCE_CHART_COMPLETE','observations':len(train),'groups':len({x.observation.group for x in train}),'tests':len(tests),'summary':hist,'actual_bpe_candidate_receipts':valid,'multitoken_spans':multitoken,'negative_controls':{'conflicting_facet':'PASS','duplicate_group':'PASS','changed_facet_or_bpe_ids':'PASS'},'actual_negative_cases':neg,'raw':raw}
 a.out.write_text(json.dumps(out,default=base.canonical,ensure_ascii=False,sort_keys=True,separators=(',',':')))
 print(json.dumps({k:v for k,v in out.items()if k not in ('raw','actual_negative_cases')},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
