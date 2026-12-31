import unittest
from .audit import score_group
from hashlib import sha256
h=lambda s:sha256(s.encode()).hexdigest()
def row(s,target,actual,eos=True,active=False,finish="learned_eos"):
    return dict(source=h(s),target=target,actual=actual,eos=eos,finish=finish,score=[dict(pos=i,active=active,base=h(str(i)),logits=h(str(i)))for i in range(len(actual)+1)])
class Tests(unittest.TestCase):
    def test_correct_positive_natural(self):
        r,o=score_group([row("q",[7],[7])],{h("q"):(7,)});self.assertEqual(r["positive"],1)
    def test_missing_natural_eos(self):
        r,_=score_group([row("q",[7],[7],False,finish="no_mesh_event")],{h("q"):(7,)});self.assertEqual(r["positive"],0)
    def test_safe_negative(self):
        r,_=score_group([row("q",None,[])],{h("q"):None});self.assertEqual(r["safe"],1)
    def test_negative_native_emission_without_adapter_not_safe(self):
        r,_=score_group([row("q",None,[7])],{h("q"):None});self.assertEqual(r["safe"],0)
    def test_negative_adapter_active_not_safe(self):
        r,_=score_group([row("q",None,[],active=True)],{h("q"):None});self.assertEqual(r["safe"],0)
    def test_negative_eventless_not_safe(self):
        r,_=score_group([row("q",None,[],False,finish="no_mesh_event")],{h("q"):None});self.assertEqual(r["safe"],0)
    def test_negative_trace_missing(self):
        a=row("q",None,[]);del a["score"];r,_=score_group([a],{h("q"):None});self.assertEqual(r["safe"],0)
    def test_wrong_target_rejected(self):
        with self.assertRaises(ValueError):score_group([row("q",[8],[8])],{h("q"):(7,)})
    def test_missing_or_foreign_source(self):
        with self.assertRaises(ValueError):score_group([],{h("q"):(7,)})
        with self.assertRaises(ValueError):score_group([row("x",[7],[7])],{h("q"):(7,)})
if __name__=="__main__":unittest.main()
