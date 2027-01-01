import unittest,itertools
from source35 import *
from cover35 import *
class Tests(unittest.TestCase):
 def test_exact_finite_cover(self):
  # Three actual pair requirements, dependency only (no unknown values).
  req=((0,1,(1,2,4,8,16,32,64,128)),(0,2,(3,6,12,24,48,96,192,129)),(1,2,(3,6,12,24,48,96,192,129)))
  m=Masks(31,31);a=((0,5),(0,6),(0,7),(1,5),(1,6),(1,7));s,n=exact(m,req,a);self.assertEqual(structural(m.add(s),req)['supported'],True)
  for k in range(len(s)):
   for q in itertools.combinations(a,k):self.assertFalse(structural(m.add(q),req)['supported'])
  self.assertRaises(ValueError,clean_actions,m,((0,0),));self.assertRaises(ValueError,clean_actions,m,((0,5),(0,5)))
 def test_actual_offer_source_revision_and_current_stale(self):
  WORLDS[80801]=(256,4,'persistent',0,'all');w,o=build(80801);e='bridge-exemplar-0';offer=o.offer(e);self.assertEqual((offer.observed.before.bit_count(),offer.observed.after.bit_count()),(5,5));self.assertEqual(len(offer.available),6);self.assertRaises(ValueError,o.request,offer,((0,9),),1)
  # Original actual history never contained held complete field.
  for op,raw in w['body'].owner._journal:
   if op=='write':
    row=Observation.parse(raw,w['body'].owner.parameters)
    if row.event==e:self.assertEqual((len(row.before),len(row.after)),(5,5))
  duplicate=o.offer(e);actions=offer.available[:1];ops,ev=o.request(offer,actions,1);change=w['body'].write(ops);self.assertEqual(change.status,'source_and_memory_current');pair,status=read_pair(w['body'],offer.keys);self.assertEqual(status,'observed');self.assertEqual(from_pair(pair),offer.observed.add(actions));self.assertRaises(ValueError,o.request,duplicate,duplicate.available[:1],1);self.assertRaises(ValueError,o.request,offer,actions,1)
  self.assertRaises(ValueError,o.offer,w['panel'][-1]['event'])
  # A genuinely source-only same-CAS ABA with identical M/directory still stales offers.
  current=o.offer(e);prior=w['body']._state();c0,c1=w['axes'][0][:2];node=w['xs'][w['s1']];tmp=KnowledgeBody.loads(w['body'].owner.dumps());write=Write(packet('temporary-facet-aba','facet-aba-witness',c0,BRIDGE[0],c1,pair.before,pair.after,(w['tag']+'-outside',node,1)),None);pin=tmp.write(write.packet,expected_prior=None).receipt;del tmp
  change=w['body'].write((write,Revoke(pin)));self.assertEqual(change.status,'source_and_memory_current');now=w['body']._state();self.assertEqual(prior[1:],now[1:]);self.assertGreater(now[0],prior[0]);self.assertRaises(ValueError,o.request,current,current.available[:1],1)
 def test_unavailable_structural_no_guess(self):
  m=Masks(15,15);req=((0,1,tuple(1<<j for j in range(N))),);r=choose(m,req,((0,4),),4,'exact',0);self.assertIsNone(r['minimum']);self.assertEqual(r['actions'],());self.assertFalse(r['end']['supported']);self.assertFalse(r['source_authority'])
if __name__=='__main__':unittest.main()
