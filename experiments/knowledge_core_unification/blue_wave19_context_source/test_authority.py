import unittest,dataclasses
from hashlib import sha256
from .authority import issue,issued,assert_issued
@dataclasses.dataclass(frozen=True)
class Obj:
 x:str
 def digest(self):return sha256(self.x.encode()).hexdigest()
class AuthorityTest(unittest.TestCase):
 def test_forged_and_tampered(self):
  a=issue(Obj('typed'));self.assertTrue(issued(a));self.assertFalse(issued(dataclasses.replace(a)))
  object.__setattr__(a,'x','different');self.assertFalse(issued(a));self.assertRaises(ValueError,assert_issued,a)
if __name__=='__main__':unittest.main()
