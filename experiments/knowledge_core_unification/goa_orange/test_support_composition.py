import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec,extract
from .test_cross_space import packet,witness
from .support_composition import ChartRows,fit_composition,fit_direct_budget
from .support_composition_hkb import ChartAnchor,CompQuery,acquire_composition_hkb,project_composition_current

def fixture(seed=43,width=4,regime='partial'):
    rng=np.random.default_rng(seed);nfit=40;ncal=6;nh=6;n=nfit+ncal+nh;L=rng.uniform(-.06,.06,(n,width));coords=[L]
    for i in (1,2):
        W=np.linalg.qr(rng.normal(size=(width,width)))[0]@np.diag(np.linspace(.8,1.2,width));coords.append(L@W+rng.uniform(-.005,.005,width))
    contexts=('chartA','chartB','chartC');entities=tuple(f'ent{i}'for i in range(n));ids=(*entities,*(f'{c}:{i}'for c in contexts for i in range(n)))
    labels=tuple(LABELS[:width//2]);b=KnowledgeBody(f'support-comp-{seed}-{regime}',ids,{'loc':('observer','object')});specs=[];packets={};groups={k:k//8 if k<nfit else 100+(k-nfit)//2 if k<nfit+ncal else 200+k for k in range(n)}
    mask=np.ones((n,3),bool)
    for k in range(nfit):
        if regime=='partial'and k%8>=4:mask[k,(k+groups[k])%3]=False
        if regime=='group_skew'and groups[k]>=2:mask[k,(groups[k]-2)%3]=False
    for i,c in enumerate(contexts):
        rows=[]
        for k,key in enumerate(entities):
            if not mask[k,i]:continue
            left=f'{c}:{k}'
            for z in range(2):b.write(witness(c,left,key,coords[i][k],f'witness:{groups[k]}:{z}',labels=labels,source=f'{left}:{z}'))
            raw=packet(c,left);packets[i,k]=raw;rows.append(raw)
        specs.append(RegionSpec(c,'scope',c,1,labels,tuple(rows)))
    # Explicit identity lookup from first existing chart per anchor, not
    # a search or target read for held queries.
    setup=[]
    for i,s in enumerate(specs):
        pp=tuple(packets[i,k]for k in range(n)if mask[k,i]and i==int(np.flatnonzero(mask[k])[0]))
        if pp:setup.append(replace(s,packets=pp))
    read=extract(b,tuple(setup));by={p.identity:p.anchor for r in read.regions for p in r.points}
    fit=tuple(ChartAnchor(by[entities[k]],groups[k],tuple((i,packets[i,k])for i in range(3)if mask[k,i]))for k in range(nfit))
    cal=tuple(ChartAnchor(by[entities[k]],groups[k],tuple((i,packets[i,k])for i in range(3)))for k in range(nfit,nfit+ncal))
    q=tuple(CompQuery(by[entities[k]],packets[0,k])for k in range(nfit+ncal,n));return b,tuple(specs),fit,cal,q,coords,mask

def direct_inventory(specs,fit,cal):
    def row(v):return replace(v,packets=tuple((i,p)for i,p in v.packets if i in (0,2)))
    return (specs[0],specs[2]),tuple(row(v)for v in fit if {i for i,_ in v.packets}>={0,2}),tuple(row(v)for v in cal)

class SupportCompositionTests(unittest.TestCase):
    def test_exact_common_matched_inventory_and_direct_budget(self):
        rng=np.random.default_rng(42);ids=tuple(map(str,range(36)));g=tuple(i//6 for i in range(36));x=rng.normal(size=(36,4));y=x@rng.normal(size=(4,4));z=y@rng.normal(size=(4,4));charts=[]
        for i,v in enumerate((x,y,z)):
            keep=[k for k in range(36)if k%6<3 or k%3!=i];charts.append(ChartRows(tuple(ids[k]for k in keep),tuple(g[k]for k in keep),v[keep]))
        charts=tuple(charts);c=fit_composition(charts,(0,1,2),'common','rank');m=fit_composition(charts,(0,1,2),'matched','rank');u=fit_composition(charts,(0,1,2),'independent','rank');d=fit_direct_budget(charts,(0,2),'affine',c.observed_rows)
        self.assertEqual(c.maps[0].fit_ids,c.maps[1].fit_ids);self.assertEqual(len(c.common_ids),18);self.assertEqual(c.paired_rows,m.paired_rows);self.assertEqual(tuple(sorted(c.maps[0].fit_groups)),tuple(sorted(m.maps[0].fit_groups)))
        self.assertGreater(u.paired_rows,c.paired_rows);self.assertLessEqual(d.observed_rows,c.observed_rows);self.assertLessEqual(d.map_bytes,c.map_bytes)
    def test_current_exact_scope_and_source_local_intermediate_revision(self):
        b,s,f,c,q,coords,mask=fixture();prior=b.dumps();a=acquire_composition_hkb(b,s,(0,1,2),f,c,tolerance=.03)
        self.assertEqual(a.status,'reported_prediction_model_only');self.assertEqual(a.fit_groups,5);self.assertEqual(a.cal_groups,3)
        dspec,df,dc=direct_inventory(s,f,c);d=acquire_composition_hkb(b,dspec,(0,2),df,dc,tolerance=.03);self.assertEqual(d.status,'reported_prediction_model_only')
        aa=project_composition_current(b,a.proof,q[0]);dd=project_composition_current(b,d.proof,q[0]);self.assertEqual(aa.status,'numeric_prediction_only');self.assertEqual(dd.status,'numeric_prediction_only');self.assertEqual(aa.hkb_calls,a.hkb_calls+1)
        self.assertFalse(any(role[1]=='chartC' and role[5].endswith(':46')for role in aa.roles))
        self.assertEqual(b.dumps(),prior);cold=project_composition_current(KnowledgeBody.loads(b.dumps()),a.proof,q[0]);self.assertEqual(aa.numerical_target_prediction,cold.numerical_target_prediction);self.assertEqual(aa.pins,cold.pins);self.assertEqual(aa.decision_sha,cold.decision_sha)
        # Exact source revision, same coordinate, intermediate only.
        b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
        self.assertEqual(project_composition_current(b,a.proof,q[0]).status,'stale_support')
        d2=project_composition_current(b,d.proof,q[0]);self.assertEqual(d2.status,'numeric_prediction_only');self.assertEqual(d2.numerical_target_prediction,dd.numerical_target_prediction);self.assertEqual(d2.pins,dd.pins);self.assertEqual(d2.decision_sha,dd.decision_sha)
    def test_forged_model_and_scope_refused(self):
        b,s,f,c,q,coords,mask=fixture();a=acquire_composition_hkb(b,s,(0,1,2),f,c,tolerance=.03);p=a.proof
        m=p.model.maps[0];bad=replace(p,model=replace(p.model,maps=(replace(m,bias=m.bias+.01),p.model.maps[1])))
        self.assertEqual(project_composition_current(b,bad,q[0]).status,'changed_or_forged_model')
        extra=extract(b,(replace(p.support[-1].spec,packets=(*p.support[-1].spec.packets,s[-1].packets[-1])),)).regions[0]
        bad=replace(p,support=(*p.support[:-1],extra));z=project_composition_current(b,bad,q[0]);self.assertEqual(z.status,'invalid_exact_support_scope');self.assertEqual(z.hkb_calls,0)
    def test_group_skew_common_refused_independent_possible(self):
        b,s,f,c,q,coords,mask=fixture(regime='group_skew')
        a=acquire_composition_hkb(b,s,(0,1,2),f,c,tolerance=.03,mode='common');self.assertEqual(a.status,'inventory_or_fit_refused')
        d=acquire_composition_hkb(b,s,(0,1,2),f,c,tolerance=.03,mode='independent');self.assertEqual(d.status,'reported_prediction_model_only')
    def test_actual_group_alias_and_query_scope_refusal(self):
        b,s,f,c,q,coords,mask=fixture();a=acquire_composition_hkb(b,s,(0,1,2),f,c,tolerance=.03);p=a.proof
        bad=replace(q[0],packet=packet('chartA','chartA:46',time=2));z=project_composition_current(b,p,bad);self.assertEqual(z.status,'invalid_query_scope');self.assertEqual(z.hkb_calls,0)
        # Reused declared CAL group merges it with real FIT group; cannot
        # count independent CAL even if each actual row has unique pins.
        c2=(replace(c[0],caller_group=f[0].caller_group),*c[1:]);self.assertEqual(acquire_composition_hkb(b,s,(0,1,2),f,c2,tolerance=.03).status,'inventory_or_fit_refused')
    def test_equal_unique_budget_and_shape_forgery(self):
        rng=np.random.default_rng(42);ids=tuple(map(str,range(36)));g=tuple(i//6 for i in range(36));x=rng.normal(size=(36,4));charts=[]
        for i,v in enumerate((x,x+1,x+2)):
            keep=[k for k in range(36)if k%6<3 or k%3!=i];charts.append(ChartRows(tuple(ids[k]for k in keep),tuple(g[k]for k in keep),v[keep]))
        c=fit_composition(tuple(charts),(0,1,2),'common','rank');m=fit_composition(tuple(charts),(0,1,2),'matched_budget','rank');self.assertLessEqual(m.observed_rows,c.observed_rows)
        b,s,f,cal,q,coords,mask=fixture();p=acquire_composition_hkb(b,s,(0,1,2),f,cal,tolerance=.03).proof
        first=p.model.maps[0];bad=replace(p,model=replace(p.model,maps=(replace(first,left=first.left.reshape(-1)),p.model.maps[1])))
        self.assertEqual(project_composition_current(b,bad,q[0]).status,'changed_or_forged_model')
    def test_actual_query_group_alias_cannot_be_independent(self):
        from ..hkb.body import _receipt
        b,s,f,c,q,coords,mask=fixture();p=acquire_composition_hkb(b,s,(0,1,2),f,c,tolerance=.03).proof
        b.revoke(_receipt(b._active['chartA:46:0'][0]))
        b.write(witness('chartA','chartA:46','ent46',coords[0][46],'witness:0:0',labels=s[0].labels,source='aliased-actual-query'))
        self.assertEqual(project_composition_current(b,p,q[0]).status,'query_actual_group_overlaps_support')
    def test_collapsed_math_parity_preserves_original_support_digest(self):
        from .support_composition import collapse_predictor
        rng=np.random.default_rng(42);ids=tuple(map(str,range(36)));g=tuple(i//6 for i in range(36));x=rng.normal(size=(36,8));charts=tuple(ChartRows(ids,g,v)for v in (x,x@rng.normal(size=(8,8)),x@rng.normal(size=(8,8))))
        for kind in ('rank','affine','orthogonal'):
            m=fit_composition(charts,(0,1,2),'common',kind);c=collapse_predictor(m);self.assertEqual(c.ordered_model_sha,m.digest)
            np.testing.assert_allclose(c.predict(x),m.predict(x),rtol=0,atol=1e-12)
            self.assertLess(c.model_bytes,m.map_bytes)
            self.assertEqual(c.model_bytes,320 if kind=='rank' else 576)
