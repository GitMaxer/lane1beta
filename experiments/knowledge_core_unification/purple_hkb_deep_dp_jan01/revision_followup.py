from pathlib import Path
from hashlib import sha256
from panel import create,SEEDS
from deep import Index,graph,dp,wire,verify
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require
from factor import sha
for seed in SEEDS:
 w=create(seed);ix=Index(w['body'],w['scope']);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][0],));g=graph(ix,q);r,c,_=dp(g);raw=wire(ix,q,g,r,c);require(r['status']=='candidate_only' and verify(w['body'],w['scope'],q,raw)==r,'unique proof');Path(f'unique-{seed}.json').write_bytes(raw)
w=create(71903);b=w['body'];ix=Index(b,w['scope']);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][1],));g=graph(ix,q);r,c,_=dp(g);raw=wire(ix,q,g,r,c);st=b._state();pins=w['edgepins'][1,4,4,0];ops=[]
for pin in pins:
 obj=next(decode(raw0) for op,raw0 in reversed(b.owner._journal) if op=='write' and decode(raw0)['source']==pin[0]);obj['revision']=1;obj['right']=w['nodes'][5][5];ops.append(Write(encode(obj),0))
change=b.write(tuple(ops));require(st[1:]==b._state()[1:] and st[0]!=b._state()[0],'source-only exact CAS');cur=Index(b,w['scope']);g0=graph(cur,q);a,c0,_=dp(g0);old_after=wire(cur,q,g0,a,c0);newq=q|{'cue':w['fields'][1,8,2]};gg=graph(cur,newq);z,cc,_=dp(gg);new=wire(cur,newq,gg,z,cc);require(r['status']=='candidate_only' and a['status']=='no_eligible_path' and z['status']=='candidate_only','revision endpoint result');require(verify(b,w['scope'],newq,new)==z,'new proof verification');require([s[1] for s,e in gg['terminals'].items() if e['eligible']]==[w['nodes'][8][2]],'revised endpoint identity');Path('revision-before-proof.json').write_bytes(raw);Path('revision-old-cue-proof.json').write_bytes(old_after);Path('revision-new-cue-proof.json').write_bytes(new);Path('revision.json').write_bytes(encode(dict(seed=w['seed'],before=st,after=b._state(),operations=change.operations,old_target=w['nodes'][8][0],new_target=w['nodes'][8][2],before_result=r,old_cue_after=a,new_cue_after=z,proofs=[sha256(x).hexdigest() for x in (raw,old_after,new)])))
