import sys,unittest
import trace_bank as tb
import relational_fact_proposal as lp
from adaptive import AdaptiveQualifier,AdaptiveReadScope
import test_trace_bank as shared
from test_index import Tests as Base
from test_independence import add
class QualifierTest(Base):
    def test_scale_threshold_and_revocation(self):
        a=AdaptiveQualifier(self.f);q=self.forward
        expected=self.f._qualify(*q)
        with a.scope()as reg:
            self.assertEqual(reg._qualify(*q),expected)
            self.assertEqual((a.stock,a.optimized),(1,0));self.assertIsNone(a.index)
            # Distinct but same-query-ineligible actual registered observations.
            for i in range(61):
                self.new_fact(f'exp-{i}',f'exp-{i}',f'Name{i}',f'Other{i}','other place')
            self.assertEqual(reg._qualify(*q),expected)
            self.assertEqual((a.stock,a.optimized),(1,1));self.assertIsNotNone(a.index)
            s,p=reg.qualify(*q);self.assertEqual(s,'QUALIFIED');self.assertTrue(reg.current(p,*q))
            reg.sources.revoke(self.b.context.occurrence_id);self.assertFalse(reg.current(p,*q));self.assertEqual(reg.qualify(*q)[0],'INSUFFICIENT')
        self.assertNotIn('_qualify',vars(self.f))
class ReadTest(shared.Tests):
    def test_trace_threshold_and_source_revoke(self):
        for i in range(16):
            self.write('a'if i%2==0 else'para',f'e{i}',[1,7,9])
            if i+1 not in (8,16):continue
            l,d=self.lease('query')
            with l,tb.FactReadScope(self.bank,self.ro,l)as a,AdaptiveReadScope(self.bank,self.ro,l)as b:
                expected=a.apical_context(self.c['query'],d,d.vector,prefix=(),pos=0)
                c={'register':0,'annotation':0}
                def profile(frame,event,arg):
                    if event=='call':
                        if frame.f_code is tb._REGISTER.__code__:c['register']+=1
                        if frame.f_code is tb.FactTraceBank._annotation.__code__:c['annotation']+=1
                old=sys.getprofile();sys.setprofile(profile)
                try:actual=b.apical_context(self.c['query'],d,d.vector,prefix=(),pos=0)
                finally:sys.setprofile(old)
                self.assertEqual(expected,actual)
                self.assertEqual(c,{'register':8,'annotation':8}if i+1==8 else{'register':1,'annotation':2})
        self.r.revoke(self.src['a'][1].occurrence_id)
        l,d=self.lease('query')
        with l,tb.FactReadScope(self.bank,self.ro,l)as a,AdaptiveReadScope(self.bank,self.ro,l)as b:
            self.assertEqual(a.apical_context(self.c['query'],d,d.vector,prefix=(1,),pos=1),b.apical_context(self.c['query'],d,d.vector,prefix=(1,),pos=1))
if __name__=='__main__':unittest.main()
