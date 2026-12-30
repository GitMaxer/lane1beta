import argparse,hashlib,json
from pathlib import Path
import numpy as np
from identity_binding import IdentityBinding
from typed_geometry import TypedAtlas64, Observation, Span,vector_sha
def source(tag,literal,role):
 raw=f'entity[{tag}] name[{literal}] {role}'.encode();loc=raw.index(literal.encode(),raw.index(b'name['));rr=raw.index(role.encode(),loc+len(literal.encode()))
 return raw,Span(loc,loc+len(literal.encode())),Span(rr,rr+len(role.encode()))
def run(seed):
 binder=IdentityBinding('HMCE-UKC-I1');atlas=TypedAtlas64(seed);records=[]
 for i in range(128):
  tag='p'+hashlib.sha256(f'{seed}/{i}'.encode()).hexdigest()[:14];literal=f'name{i//2}';alias=f'alt{i}';rows=[]
  for j,(name,role)in enumerate(((literal,'giver'),(alias,'receiver'))):
   raw,x,y=source(tag,name,role);sid=f'seed{seed}/{i}/{j}';pin=binder.register(sid,0,f'group{i}/{j}',raw)
   obs=Observation(sid,0,raw,x,role=y);r=binder.detached_anchor(atlas,obs,pin)
   q=atlas.encode(obs,variant='fixed').typed;v=r['typed'];rows.append(dict(literal=name,identity_sha=vector_sha(v[:20]),literal_sha=vector_sha(q[:20]),same_residual=bool(np.array_equal(v[20:],q[20:])),source_pin=pin.claim_sha))
  records.append(dict(id=i,tag=tag,rows=rows,same_anchor=rows[0]['identity_sha']==rows[1]['identity_sha']))
 ambiguous=[binder.candidates(f'name{i}')for i in range(64)]
 assert all(x.status=='ambiguous' and x.authorized_digest is None for x in ambiguous)
 before=sum(records[2*i]['rows'][0]['literal_sha']==records[2*i+1]['rows'][0]['literal_sha']for i in range(64))
 after=sum(records[2*i]['rows'][0]['identity_sha']==records[2*i+1]['rows'][0]['identity_sha']for i in range(64))
 aliases=sum(z['same_anchor']for z in records);res=sum(v['same_residual']for z in records for v in z['rows'])
 return dict(seed=seed,n=128,source_claims=256,literal_same_name_pair_collision=before,tagged_pair_collision=after,alias_anchor_stable=aliases,residual_byte_exact=res,ambiguous_refused=len(ambiguous),records=records)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps({'detached':True,'rows':[run(s)for s in(5723,5741,5743)]},indent=2))
