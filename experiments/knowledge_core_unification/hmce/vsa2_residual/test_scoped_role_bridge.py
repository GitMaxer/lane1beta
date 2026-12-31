"""Exact source/bank/context receipt bridge contracts."""
import unittest
from hashlib import sha256
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation_interface import (
    ClauseEvidence,span_view,fit_pair
)
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import (
    ContextReceipt,OrientationBank
)
from .scoped_role_bridge import route_scoped


def h(x):return sha256(x.encode()).hexdigest()


class ScopedRoleTests(unittest.TestCase):
    def make(self):
        basis=np.eye(64);a=basis[[0,10,1]];b=basis[[0,11,1]];spans=((0,1),(2,3))
        va=np.array(span_view(a,spans));vb=np.array(span_view(b,spans));fit=[]
        sigs=((False,True,False,False,True,False),(False,False,True,True,False,False))
        for g in range(8):
            for j,sig in enumerate(sigs):
                for i,x in enumerate((va,vb)):
                    for k,y in enumerate((va,vb)):
                        fit.append((f'fit{g}',j^int(i!=k),{'last':(sig,x,y)},h(f'fit{g}:{j}:{i}:{k}')))
        pair=fit_pair(fit);anchors=[];cal=[]
        for i in range(8):
            tok=a if i%2==0 else b
            anchors.append(ClauseEvidence.from_tokens(f'a{i}',h(f'a{i}'),tok,spans,i%2))
            cal.append(ClauseEvidence.from_tokens(f'c{i}',h(f'c{i}'),tok,spans,i%2))
            cal.append(ClauseEvidence(f'u{i}',h(f'u{i}'),None,None))
        bank=OrientationBank();bank=bank.with_context('scope',pair,anchors,cal,expected_digest=bank.digest())
        return bank,a,b,spans

    def test_receipt_digest_and_context_candidate(self):
        bank,x,y,spans=self.make();source=h('actual-source')
        rec=ContextReceipt.from_observation('scope',source,x,spans)
        p=bank.digest();m=bank.entries[0].model.digest()
        def call(receipt=rec,tokens=x,bank_pin=p,model_pin=m,expected_source=source,context='scope'):
            return route_scoped(bank,receipt,tokens,spans,expected_bank_pin=bank_pin,
                                expected_model_pin=model_pin,expected_context=context,
                                expected_source_sha=expected_source)
        z=call()
        self.assertEqual((z.status,z.agent,z.patient),('candidate',0,1))
        self.assertEqual(z.source_sha,source);self.assertEqual(z.model_pin,m)
        self.assertFalse(z.execution_permitted);self.assertIsNone(z.witnessed)
        self.assertIsNone(call(tokens=y).vector)
        self.assertIsNone(call(bank_pin='a'*64).vector)
        self.assertIsNone(call(model_pin='b'*64).vector)
        self.assertIsNone(call(expected_source=h('foreign')).vector)
        self.assertIsNone(call(context='other').vector)
        self.assertIsNone(call(receipt=replace(rec,origin='inferred')).vector)
        unknown=ContextReceipt.from_observation('unknown',source,x,spans)
        self.assertIsNone(call(receipt=unknown,context='unknown',model_pin=None).vector)


if __name__=='__main__':unittest.main()
