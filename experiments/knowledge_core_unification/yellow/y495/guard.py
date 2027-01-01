"""Read-only actual typed HKB append guard adversarial checks."""
import argparse,json
from pathlib import Path
from dataclasses import replace
from experiments.knowledge_core_unification.yellow.y474.run import fixture
from experiments.knowledge_core_unification.yellow.y466.capture import make_core,key
from experiments.knowledge_core_unification.yellow.y464.append_chart import start as cs,append as ca
from experiments.knowledge_core_unification.hkb.bound_world import record
from .append_bridge import start,extend,Protected

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=27641;body,m,states,src,_,_=fixture(seed);core,lex,_=make_core(seed,a.assets,m,src);checks=[]
 def reject(name,fn):
  try:fn()
  except ValueError as ex:checks.append(dict(name=name,refused=True,reason=str(ex)))
  else:raise AssertionError('unsafe append accepted: '+name)
 try:
  c=cs(core,lex,m);b=start(c,core,lex,m);c=ca(c,core,lex,m,key(src[0]['id']));b,_=extend(b,c,core,lex,m);record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m2=m.refresh();c2=ca(c,core,lex,m2,key(src[1]['id']));f=c2.entries[-1].qualified.packet.h().ravel();old=b.identity
  reject('dependent_protected_new_direction',lambda:extend(b,c2,core,lex,m2,extra_protected=(Protected.capture(f,'synthetic_exact_collision','synthetic_stress'),)))
  reject('synthetic_claimed_authoritative',lambda:extend(b,c2,core,lex,m2,extra_protected=(Protected.capture(f,'forged','authoritative_field'),)))
  reject('altered_bridge_digest',lambda:extend(replace(b,identity='0'*64),c2,core,lex,m2))
  reject('stale_chart',lambda:extend(b,c,core,lex,m2));assert b.identity==old
  clone,mm,st,ss,_,_=fixture(seed);cc=cs(core,lex,mm);cc=ca(cc,core,lex,mm,key(ss[0]['id']));record(clone,'obs-'+ss[1]['id'],ss[1]['id'],st[ss[1]['id']]);mm=mm.refresh();cc=ca(cc,core,lex,mm,key(ss[1]['id']));reject('same_namespace_different_live_owner',lambda:extend(b,cc,core,lex,mm));assert b.identity==old
  a.out.write_text(json.dumps(checks,indent=2)+'\n');print(checks)
 finally:core.close()
if __name__=='__main__':main()
