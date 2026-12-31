import unittest
from .gate import qualify,classify

class GateTests(unittest.TestCase):
 def test_source_only_boundary(self):
  p={'A':(.98,.01,.01),'B':(.01,.98,.01)};r=[dict(prompt='A',selected_index=1,selected_sha='a'*64)]*3;pin='b'*64;w=qualify(('A',),p,r,pin)
  self.assertEqual(classify(w,1,'a'*64,p['A'],pin)[0],'consistent');self.assertEqual(classify(w,1,'a'*64,p['B'],pin)[0],'source_conflict');self.assertEqual(classify(w,1,'c'*64,p['A'],pin)[0],'unqualified');self.assertEqual(classify(w,1,'a'*64,p['A'],'d'*64)[0],'unqualified')
 def test_ambiguous_source_same_row_refuses(self):
  p={'A':(.98,.01,.01),'B':(.01,.98,.01)};r=[dict(prompt='A',selected_index=1,selected_sha='a'*64)]*3+[dict(prompt='B',selected_index=1,selected_sha='a'*64)]*3;self.assertEqual(qualify(('A','B'),p,r,'b'*64),{})
 def test_no_repeated_observation(self):
  self.assertEqual(qualify(('A',),{'A':(1.,0.,0.)},[dict(prompt='A',selected_index=1,selected_sha='a'*64)],'b'*64),{})

if __name__=='__main__':unittest.main()
