"""Exact crossed retention decomposition from already observed physical M reads."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y323.operator import unit_feature,old_span
from ..y323.audit import evaluate as audit323
from ..y325.audit import evaluate as audit325
def run(doc):
    c=doc['capture'];seed=c['seed'];primary=(audit325 if seed in (22701,22703,22707) else audit323)(doc)
    A=c['phases']['old'];B=c['phases']['new'];names=c['groups']['old']
    def key(r):return r['source'],r['cue']
    qa={key(r):r for r in A['read'] if r['source'] in names};qb={key(r):r for r in B['read'] if r['source'] in names};assert set(qa)==set(qb)
    def feature(r):
        first=r['first'];return None if first is None else unit_feature(unpack(r['rows'][first]['afferent']))
    X=[feature(r) for r in A['training']];Q=old_span([v for v in X if v is not None]);a=unpack(A['operators']['afferent_protect']);b=unpack(B['operators']['afferent_protect'])
    rows=[]
    for k in qa:
        r,s=qa[k],qb[k];assert r['pins']==s['pins'] and r['input']==s['input']
        x=feature(r);z=feature(s)
        if x is None or z is None:continue
        y=np.asarray(c['truth'][k[0]]['target']);ma=x@a;mb=z@b
        np.testing.assert_allclose(ma,r['predictions']['afferent_protect'],atol=1e-10,rtol=0.);np.testing.assert_allclose(mb,s['predictions']['afferent_protect'],atol=1e-10,rtol=0.)
        e=lambda p:float(np.mean((p-y)**2))
        aa,ab,ba,bb=e(ma),e(x@b),e(z@a),e(mb)
        state=.5*((ba-aa)+(bb-ab));operator=.5*((ab-aa)+(bb-ba))
        assert abs(state+operator-(bb-aa))<1e-12
        rows.append(dict(source=k[0],cue=k[1],aa=aa,ab=ab,ba=ba,bb=bb,state=state,operator=operator,x_A_outside=float(np.linalg.norm(x-Q@(Q.T@x))),x_B_outside=float(np.linalg.norm(z-Q@(Q.T@z))),feature_cosine=float(x@z),operator_effect_A=float(np.linalg.norm(x@(b-a))),operator_effect_B=float(np.linalg.norm(z@(b-a)))))
    totals={k:float(np.mean([r[k] for r in rows])) for k in ('aa','ab','ba','bb','state','operator','x_A_outside','x_B_outside','feature_cosine','operator_effect_A','operator_effect_B')}
    return dict(seed=seed,scope='crossed physical read features and historical M copies, no new native event',actual_physical_ticks_added=0,original_physical_missing=primary['physical_missing'],held_rows=len(rows),totals=totals,rows=rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['totals']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
