import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec
from .test_cross_space import packet,witness
from .temporal_atlas import fit_temporal,validate_times
from .temporal_atlas_hkb import TemporalRow,acquire_temporal,forecast_current

def fixture():
    rng=np.random.default_rng(42);n=24;d=8;x=rng.uniform(-.02,.02,(n,d));y=x+.003;z=y+.003;coords=(x,y,z);times=(10,12,14);ctx='temporal';labels=tuple(LABELS[:4]);entities=tuple(f'ent{i}'for i in range(n));left=tuple(f'obs{i}'for i in range(n));body=KnowledgeBody('temporal-fixture',(*entities,*left),{'loc':('observer','object')});specs=[]
    groups=[i//4 if i<16 else 10+(i-16)//2 if i<20 else 20+i for i in range(n)]
    for j,t in enumerate(times):
        rows=[]
        for i,k in enumerate(left):
            for a in range(2):body.write(witness(ctx,k,entities[i],coords[j][i],f'g{groups[i]}:{a}',labels=labels,time=t,source=f'{k}:{t}:{a}',event=f'{k}:{t}'))
            rows.append(packet(ctx,k,time=t))
        specs.append(RegionSpec(f't{t}','scope',ctx,t,labels,tuple(rows)))
    rows=tuple(TemporalRow(groups[i],tuple(s.packets[i]for s in specs))for i in range(n))
    return body,tuple(specs),rows[:16],rows[16:20],rows[20:],coords

class TemporalTests(unittest.TestCase):
    def test_numeric_cap_and_order(self):
        rng=np.random.default_rng(11);a=rng.normal(size=(40,8));b=a.copy();b[:,0]+=a[:,1];c=b.copy();c[:,1]+=b[:,0]
        x=np.stack((a,b,c),axis=1);g=np.repeat(np.arange(5),8)
        f=fit_temporal(x,g,'ordered_residual');self.assertLessEqual(f.model_bytes,576);self.assertGreater(np.max(abs(f.predict(a)-f.predict(a,reverse=True))),.1)
        for kind in ('direct','shared'):
            self.assertEqual(fit_temporal(x,g,kind).model_bytes,576)
        with self.assertRaises(ValueError):validate_times((10,14,12),2)
    def test_exact_current_and_revision(self):
        b,s,f,c,q,x=fixture();old=b.dumps();a=acquire_temporal(b,s,f,c,step=2,tolerance=.02)
        self.assertEqual(a.status,'numeric_forecast_model_only');p=a.proof
        z=forecast_current(b,p,q[0].packets[0]);self.assertEqual(z.status,'numeric_forecast_only');self.assertEqual(z.forecast_time,14);self.assertEqual(z,forecast_current(KnowledgeBody.loads(old),p,q[0].packets[0]));self.assertEqual(old,b.dumps())
        # Actual held future untouched by forecast; equal-value revision does not alter it.
        b.write(witness('temporal','obs20','ent20',x[2][20],'g40:0',labels=s[2].labels,time=14,source='obs20:14:0',event='obs20:14',revision=1),expected_prior=0)
        self.assertEqual(z,forecast_current(b,p,q[0].packets[0]))
        b.write(witness('temporal','obs0','ent0',x[1][0],'g0:0',labels=s[1].labels,time=12,source='obs0:12:0',event='obs0:12',revision=1),expected_prior=0)
        self.assertEqual(forecast_current(b,p,q[0].packets[0]).status,'stale_temporal_support')
    def test_missing_order_and_forgery(self):
        b,s,f,c,q,x=fixture();self.assertEqual(acquire_temporal(b,s[::-1],f,c,step=2).status,'invalid_order_inventory')
        self.assertEqual(acquire_temporal(b,s,(replace(f[0],packets=f[0].packets[:2]),*f[1:]),c,step=2).status,'invalid_order_inventory')
        p=acquire_temporal(b,s,f,c,step=2).proof;self.assertIsNotNone(p)
        self.assertEqual(forecast_current(b,replace(p,model_sha='0'*64),q[0].packets[0]).status,'changed_or_forged_model')
        self.assertEqual(forecast_current(b,p,q[0].packets[1]).status,'invalid_order_or_query')
        self.assertEqual(forecast_current(b,p,q[0].packets[0]).hkb_calls,61)
    def test_missing_actual_middle_and_group_alias(self):
        from ..hkb.body import _receipt
        b,s,f,c,q,x=fixture();p=acquire_temporal(b,s,f,c,step=2).proof
        for k in ('obs0:12:0','obs0:12:1'):b.revoke(_receipt(b._active[k][0]))
        self.assertEqual(acquire_temporal(b,s,f,c,step=2).status,'missing_order_or_support')
        self.assertEqual(forecast_current(b,p,q[0].packets[0]).status,'stale_temporal_support')
        b,s,f,c,q,x=fixture();b.revoke(_receipt(b._active['obs16:10:0'][0]))
        b.write(witness('temporal','obs16','ent16',x[0][16],'g0:0',labels=s[0].labels,time=10,source='aliased-actor',event='obs16:10'))
        self.assertEqual(acquire_temporal(b,s,f,c,step=2).status,'missing_order_or_support')
