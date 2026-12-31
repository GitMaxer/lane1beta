import unittest
from dataclasses import replace
import numpy as np
from ...hkb.lattice import Field
from .polysemy import Source,Witness,Memory,Alternative,read_alternatives
from .geometry import coords,Local,fit
from .corpus import rows,fresh_rows

def src(i,label,word=11):
    rng=np.random.default_rng(i);z=np.zeros(768);z[label]=1;z+=rng.normal(0,.002,768)
    return Source(f'source {i}',(10,word,20+i),(1,2),z[:64],np.r_[z[:64],z[:64]],z)
def make(word=11):
    rows=[]
    for j in range(3):
        f=Field(((10,10+j*17,tuple(float(i==j) for i in range(3))),))
        for i in range(8):
            k=j*20+i+word*100
            rows.append(Witness(f'{word}:{k}',src(k,j,word),'fit' if i<4 else 'cal',f's{j}',f))
    for i in range(4):
        k=word*100+80+i;rows.append(Witness(f'{word}:{k}',src(k,7,word),'cal',None,None))
    return rows
class Stage6(unittest.TestCase):
    def test_external_source_separation_and_immutable_generation(self):
        z=Memory('lexical',True,policy='local-contrast');a=make();m=z.update(a,expected_pin=z.pin)
        self.assertEqual(len(m.charts),1)
        with self.assertRaises((TypeError,AttributeError)):m.charts[(99,)]=None
        with self.assertRaises(AttributeError):m.pin='forged'
        with self.assertRaises(ValueError):m.update(a,expected_pin=m.pin)
        with self.assertRaises(ValueError):m.update((replace(a[0],group='renamed'),),expected_pin=m.pin)
        with self.assertRaises(ValueError):m.update((),expected_pin=z.pin)
        with self.assertRaises(ValueError):replace(a[0],origin='prediction')
        self.assertEqual(Memory.restore(m.snapshot(),expected_pin=m.pin).pin,m.pin)
        with self.assertRaises(ValueError):Memory.restore(m.snapshot(),expected_pin='a'*64)
    def test_context_sense_and_local_conflict(self):
        a,b=make(11),make(12);z=Memory('lexical',False,policy='local-contrast');m=z.update(a+b,expected_pin=z.pin)
        k=(11,);f=m.charts[k];q=src(1900,0)
        # Exact same lexical key, separate observed context prototypes.
        self.assertEqual(len(f.regions),3)
        w=replace(a[0],group='new-independent',source=src(1950,0),field=Field(((10,63,(0.,0.,1.)),)))
        v=m.update((w,),expected_pin=m.pin)
        self.assertNotIn('s0',{r.sense for r in v.charts[k].regions})
        self.assertIs(v.charts[(12,)],m.charts[(12,)])
        r=v.update(revoke=(w.pin,),expected_pin=v.pin);self.assertEqual(r.charts[k].pin,f.pin)
        self.assertIsNone(m.read(q,expected_pin=z.pin,expected_source_pin=q.pin).sense)
    def test_no_silent_alternative_renormalization(self):
        z=Memory('lexical',False,policy='local-contrast');m=z.update(make(),expected_pin=z.pin)
        a,b=src(1901,0),src(1902,1)
        x=Alternative('left',.3,a,a.pin);y=Alternative('right',.7,b,'a'*64)
        r=read_alternatives(m,(x,y),expected_pin=m.pin)
        self.assertEqual(r['status'],'alternative_refused');self.assertEqual([x[1] for x in r['rows']],[.3,.7]);self.assertFalse(r['execution_permitted'])
        with self.assertRaises(ValueError):read_alternatives(m,(x,),expected_pin=m.pin)
    def test_64_axes_and_missing_mask_no_imputation(self):
        r=np.random.default_rng(42);n=64
        w=r.dirichlet(np.ones(3),size=(n,64));l=r.integers(0,64,size=(n,64))
        x=coords(w,l);y=np.tile(np.arange(n)%2,(64,1)).T
        a=fit(x[:40],y[:40],x[40:],y[40:],True)
        known=np.ones(y.shape,bool);known[:,7]=False;masked=np.where(known[...,None],x,np.nan)
        q=a.predict(masked,known);self.assertTrue(np.all(q[:,7]==-1));self.assertEqual(q.shape,(n,64))
    def test_corpus_fresh_disjoint(self):
        a,b=rows(),fresh_rows()
        self.assertFalse({x.text for x in a}&{x.text for x in b})
        self.assertEqual(len({x.group for x in a+b}),len(a+b))
if __name__=='__main__':unittest.main()
