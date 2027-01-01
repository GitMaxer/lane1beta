import copy,unittest
from .certificate import verify_binding,canonical,sha
class Test(unittest.TestCase):
 def test_binding_and_no_authority(self):
    p=dict(owner='o',memory256='a',memory512='b',route={'key':['s']},token_ids_sha256='t',raw_sha256='r',raw_bytes=12,prefix_sha256='x',end_clock=8,execution_permitted=False,post_prefix_owner_state_sealed=False);expected={k:v for k,v in p.items() if k not in ('execution_permitted','post_prefix_owner_state_sealed')};r=dict(payload=p,sha256=sha(canonical(p)));self.assertFalse(verify_binding(r,expected))
    for key in expected:
        q=copy.deepcopy(r);q['payload'][key]='wrong';q['sha256']=sha(canonical(q['payload']))
        with self.assertRaises(ValueError):verify_binding(q,expected)
    q=copy.deepcopy(r);q['payload']['execution_permitted']=True;q['sha256']=sha(canonical(q['payload']))
    with self.assertRaises(ValueError):verify_binding(q,expected)
 def test_full_metadata_pin_detects_rehash(self):
    p=dict(owner='o',memory256='a',memory512='b',route={'key':['s']},token_ids_sha256='t',raw_sha256='r',raw_bytes=12,prefix_sha256='x',end_clock=8,execution_permitted=False,post_prefix_owner_state_sealed=False);expected={k:v for k,v in p.items() if k not in ('execution_permitted','post_prefix_owner_state_sealed')};p.update(physical_ticks=3,start_clock=5,context='A');r=dict(payload=p,sha256=sha(canonical(p)));pin=r['sha256'];self.assertFalse(verify_binding(r,expected,expected_receipt_sha256=pin))
    for key,value in [('physical_ticks',8),('start_clock',0),('context','D')]:
        q=copy.deepcopy(r);q['payload'][key]=value;q['sha256']=sha(canonical(q['payload']))
        with self.assertRaises(ValueError):verify_binding(q,expected,expected_receipt_sha256=pin)
if __name__=='__main__':unittest.main()
