"""Wave18: input pins are independent, malformed numerical inputs fail closed."""
import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .access import compile_access,project
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ..purple_vsa2_provenanced_receiver_p303.plan import Evidence
from ..purple_vsa2_scoped_source_alias_p304.alias import Memory,Observation

def H(x):return sha256(x.encode()).hexdigest()

class SpanAdmission(unittest.TestCase):
    def setUp(self):
        self.text='warm wet'
        self.split=lambda x:x.split(' ') if not x.startswith(' ') else [' warm',' wet']
        self.encode=lambda x: {' warm':(1,), ' wet':(2,), ' cold':(3,)}[x]
        self.ids=(1,2);self.scope='material';self.owner=H('owner');self.space=H('space');self.observer=H('observer');self.tokenizer=H('BPE')
        self.source=make_plan(self.text,self.tokenizer,self.split,self.encode,self.ids)
        self.evidence=Evidence(self.source.input_digest,self.source.digest,self.observer,self.scope,('observed_in_scope','observed_in_scope'),((0,),(1,)))
        roles=('temperature','moisture');theta=np.zeros((2,64));theta[:,0]=[1,-1]
        self.access=compile_access(self.owner,self.space,self.tokenizer,roles,theta,np.zeros((2,64)))
        m=Memory();self.memory=m.revise(tuple(Observation(H(w),self.scope,r,w,w)for r,w in zip(roles,('warm','wet'))),expected=m.sha)
        self.kw=dict(text=self.text,ids=self.ids,expected_access=self.access.sha,expected_source=self.source.input_digest,expected_evidence=self.evidence.sha,expected_evidence_owner=self.observer,expected_receiver_owner=self.owner,expected_space=self.space,expected_memory=self.memory.sha,expected_scope=self.scope)
    def run_project(self,*,encode=None,project_token=None,access=None,memory=None,kw=None):
        def vec(i):
            v=np.zeros(64);v[0]=1 if i==1 else -1;return v
        return project(access or self.access,self.source,self.evidence,memory or self.memory,project_token or vec,encode or self.encode,self.split,**(self.kw|(kw or {})))
    def test_exact_nominal_and_alias_conflict(self):
        result=self.run_project();self.assertEqual([x['coordinate']for x in result['axes']],[1.,1.])
        self.assertFalse(result['fact_authority']);self.assertFalse(result['execution_permitted'])
        # Different meaning for only the first role; the second remains qualified.
        m=self.memory.revise((Observation(H('independent source'),self.scope,'temperature','warm','cold'),),expected=self.memory.sha)
        with self.assertRaises(ValueError):self.run_project(memory=m)
        q=self.run_project(memory=m,kw={'expected_memory':m.sha})
        self.assertEqual(q['axes'][0]['status'],'conflict');self.assertTrue(q['axes'][1]['qualified'])
    def test_canonical_oov_and_nan_refused(self):
        # Actual source still tokenizes to [1,2], but alias canonical is an invalid BPE ID.
        m=Memory();m=m.revise((Observation(H('cold source'),self.scope,'temperature','warm','cold'),
                 Observation(H('wet source'),self.scope,'moisture','wet','wet')),expected=m.sha)
        with self.assertRaisesRegex(ValueError,'canonical span tokens'):
            self.run_project(memory=m,encode=lambda s:(50257,) if s==' cold' else self.encode(s),kw={'expected_memory':m.sha})
        with self.assertRaisesRegex(ValueError,'role projection'):
            self.run_project(project_token=lambda i:np.full(64,np.nan))
        with self.assertRaisesRegex(ValueError,'source BPE'):
            self.run_project(kw={'ids':(True,2)})
    def test_overflow_is_not_qualified_after_clip(self):
        theta=np.ones((2,64))*1e300
        a=compile_access(self.owner,self.space,self.tokenizer,self.access.roles,theta,np.zeros((2,64)))
        with self.assertRaisesRegex(ValueError,'nonfinite role score'):
            self.run_project(access=a,kw={'expected_access':a.sha},project_token=lambda i:np.full(64,1e300))
if __name__=='__main__':unittest.main()
