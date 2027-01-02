"""Exact same-call conditioned equivalence with original per-key witnesses."""
import os,itertools,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .test_observed_cutset import TOPO,fixture,raw_condition_oracle
from .benchmark_observed_treewidth import raw_inventory
from . import observed_cutset as mod
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count

def group_fixture(c,seed,n,kind,regime):
    if regime not in ('duplicate_classes','duplicate_filtered'):return fixture(c,seed,n,kind,regime)
    rng=random.Random(seed);topo,cutset,order=TOPO[kind];count=len(cutset)+len(order);C=set(cutset)
    names=tuple(tuple(f's{j}-{k}' for k in range(n)) for j in range(count));types=tuple(f'T{j}' for j in range(count))
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j,(l,r) in enumerate(topo):
        role=f'r{j}';roles.append(c.Role(role,types[l],types[r],False));source='g0' if regime=='duplicate_filtered' and j%2==0 else None
        atoms.append(PatternAtom(f'x{l}',role,f'x{r}',source))
        for x,a in enumerate(names[l]):
            for y,b in enumerate(names[r]):
                if (l in C)!=(r in C):
                    cv,rv=(x,y) if l in C else (y,x)
                    if cv%3==rv%3:continue
                    fgroup='g0' if source and (cv%3+rv)%2==0 else 'g1' if source else f'g{(x+y+j)%3}'
                elif l in C and r in C:
                    fgroup='g0' if source and (x%3+y%3)%2==0 else 'g1' if source else f'g{(x+y+j)%3}'
                else:
                    if rng.random()<.2:continue
                    fgroup='g0' if source and (x+y)%2==0 else 'g1' if source else f'g{(x+y+j)%3}'
                facts.append(c.Fact(f'f{j}_{x}_{y}','scope',a,role,b,fgroup))
                if rng.random()<.1:facts.append(c.Fact(f'd{j}_{x}_{y}','scope',a,role,b,'duplicate-source'))
    rng.shuffle(facts);w=c.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(count))
    p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))
    return w,p,tuple(f'x{j}' for j in cutset),tuple(f'x{j}' for j in order)

def raw_groups(w,p,cutset):
    """Independent class count from actual raw pair membership, not producer keys."""
    names,domains,tables,_=raw_inventory(w,p);C=set(cutset);groups={};valid=0
    for key in itertools.product(*(domains[x] for x in cutset)):
        v=dict(zip(cutset,key));guard=True;parts=[]
        for a,t in zip(p.atoms,tables):
            L=a.left in C;R=a.right in C
            if L and R:
                if (v[a.left],v[a.right]) not in t:guard=False
            elif L!=R:
                fixed=a.left if L else a.right;other=a.right if L else a.left
                allowed=tuple(y for y in domains[other] if ((v[fixed],y) if L else (y,v[fixed])) in t)
                parts.append((other,allowed))
        if guard:valid+=1;signature=(True,tuple(parts))
        else:signature=(False,key)
        groups.setdefault(signature,[]).append(key)
    valid_groups=sum(key[0] for key in groups)
    return len(groups),valid_groups,valid,tuple(tuple(v) for v in groups.values())

class TestCutsetGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='condition_grouped',cap=1000000,limits=CutsetBudget()):
        return read_cutset_count(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_classes_and_per_key_source_witness(self):
        for j,k in enumerate(('k4','k4_tail','k4_forest','overlap','wheel','two_cutset','k4_two','star6','articulation','self_cross')):
            for regime in ('complete','duplicate_classes','duplicate_filtered','functional','sparse'):
                w,p,cutset,order=group_fixture(self.c,373301+j,3,k,regime)
                truth,slots,conditions=raw_condition_oracle(w,p,cutset,order);groups,valid_groups,valid,_=raw_groups(w,p,cutset)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for obj in ('count','selected','all'):
                    i=CutsetIntent(p,cutset,order,True,chosen if obj=='selected' else (),obj=='all')
                    a=self.read(w,i);b=self.read(w,i,'condition_bucket')
                    self.assertTrue(a.count_independently_verified and a.class_membership_independently_verified,(k,regime,obj,a.reason))
                    self.assertEqual((a.pattern_count,a.conditions,a.selected,a.expanded_patterns,a.slots,a.current_edges),
                                     (b.pattern_count,b.conditions,b.selected,b.expanded_patterns,b.slots,b.current_edges))
                    self.assertEqual(a.group_count,groups);self.assertEqual(a.residual_computations,valid_groups)
                    self.assertEqual(a.reused_conditions,a.cutset_universe-groups)
                    self.assertEqual(a.conceptual_message_cells,b.message_cells)
                    self.assertLessEqual(a.message_cells,b.message_cells)
    def test_same_indicator_different_actual_source_ids(self):
        w,p,cutset,order=group_fixture(self.c,731201,6,'k4','complete')
        a=tuple(v.subjects[0] for v in p.variables);b=(p.variables[0].subjects[1],)+a[1:]
        i=CutsetIntent(p,cutset,order,True,(a,b))
        r=self.read(w,i);self.assertTrue(r.count_independently_verified);self.assertEqual(r.group_count,1)
        self.assertEqual(r.residual_computations,1)
        self.assertNotEqual(r.selected[0].observed.atom_edge_ids,r.selected[1].observed.atom_edge_ids)
        truth,_,_=raw_condition_oracle(w,p,cutset,order);d={x.subjects:x for x in truth}
        self.assertEqual(tuple(s.observed for s in r.selected),(d[a],d[b]))
    def test_caps_and_tampered_class_membership(self):
        w,p,cutset,order=group_fixture(self.c,78121,8,'k4','complete');i=CutsetIntent(p,cutset,order,True)
        grouped=self.read(w,i);ordinary=self.read(w,i,'condition_bucket')
        self.assertTrue(grouped.count_independently_verified);self.assertLess(grouped.message_cells,ordinary.message_cells)
        cap=CutsetBudget(max_total_message_cells=grouped.message_cells)
        self.assertTrue(self.read(w,i,limits=cap).count_independently_verified)
        self.assertFalse(self.read(w,i,'condition_bucket',limits=cap).count_independently_verified)
        for limits in (CutsetBudget(max_groups=0),CutsetBudget(max_signature_entries=1)):
            self.assertFalse(self.read(w,i,limits=limits).count_independently_verified)
        original=mod._class_key
        def wrong(*a):
            guard,rows=original(*a);return guard,rows[:-1]
        with patch.object(mod,'_class_key',wrong):self.assertEqual(self.read(w,i).status,'refused')
        verify=mod._verify_classes
        def duplicate(groups,ref_groups,*a):
            next(iter(ref_groups.values())).members.append(next(iter(ref_groups.values())).members[0])
            return verify(groups,ref_groups,*a)
        with patch.object(mod,'_verify_classes',duplicate):self.assertEqual(self.read(w,i).status,'refused')
        for cap in (0,1,1000,grouped.work_units-1,grouped.work_units):
            r=self.read(w,i,cap=cap);self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.pattern_count,grouped.pattern_count)
            else:self.assertFalse(r.class_membership_independently_verified or r.conditions or r.current_edges)
    def test_current_source_revision_and_reversed_cutset(self):
        w,p,cutset,order=group_fixture(self.c,84121,4,'k4_two','duplicate_filtered');i=CutsetIntent(p,cutset[::-1],order,True)
        a=self.read(w,i);b=self.read(w,i,'condition_bucket');self.assertEqual((a.pattern_count,a.conditions),(b.pattern_count,b.conditions))
        f=next(f for f in w.facts if f.scope==p.context and f.source=='g0')
        y=w.revise(retract=(f.key,),add=(replace(f,source='new-group'),))
        old=replace(i,pattern=replace(p,generation=y.version));self.assertEqual(self.read(y,old).status,'refused')
        new=replace(old,pattern=replace(old.pattern,scope_version=y.scope_versions[p.context]));a=self.read(y,new);b=self.read(y,new,'condition_bucket')
        self.assertTrue(a.class_membership_independently_verified);self.assertEqual((a.pattern_count,a.conditions),(b.pattern_count,b.conditions))

if __name__=='__main__':unittest.main()
