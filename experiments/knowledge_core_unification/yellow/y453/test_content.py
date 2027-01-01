import pytest
from .content import ids
class C:
 CONTENT_STOP={'the'}
 def decode_token(self,t):return {1:' the',2:' held',3:'-',4:'3',5:'11',6:'.'}[t]
def test_short_numeric_retained_only():
 c=C();assert ids(c,[1,2,3,4,6],lambda x:[2])==[2,4]
 assert ids(c,[1,2,3,5,6],lambda x:[2])==[2,5]
 with pytest.raises(ValueError):ids(c,[1,2,3,4,6],lambda x:[])
