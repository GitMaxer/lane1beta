"""Actual native clocked full-score parity; source proof mocked only in this test."""
import unittest
from test_native_rehearsal_component import ActualCapture
from actual_score_crossover import score,crossover
from native_flat_scope import t_sha
from relation_acquisition import A,AH,B,BH,EOS
from ziwago.cortex.spiking_language import _PREDICTIONS
class Crossover(unittest.TestCase):
    def test_exact_native_full_vocab_score_and_refusal(self):
        m,out,l=ActualCapture().fixture();f=l.decoder_input(l.last_features).detach().cpu().contiguous().clone()
        ids=tuple(l.token_ids);W=l.w_projector.detach().clone();actual=_PREDICTIONS[l][2]
        s=score(f,W,ids,102);self.assertEqual(s['scores_sha'],t_sha(actual))
        proof={sid:dict(source={'source':sid,'revision':0},feature=f,receipt=dict(target=102,scores_sha=t_sha(actual)),key='all')for sid in A+AH+B+BH}
        a=dict(owner='fixture1',token_ids=ids,proof=proof,weights={'all':W},pins={'all':t_sha(W)})
        b={**a,'owner':'fixture2','proof':dict(proof)}
        r=crossover(a,b);self.assertEqual(r['exact_rows'],12)
        b['proof'][A[0]]={**proof[A[0]],'source':{'source':A[0],'revision':1}}
        r=crossover(a,b);self.assertEqual(r['exact_rows'],11)
