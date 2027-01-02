"""G05: exact C role selection -> original native RACR path, actual tiny Flat.

Cue is a known mixed-source component cue constructed from observed pages, not
an independently learned BPE linguistic query. Selection uses explicit stock
ZAP fixture activation; physical session computes its own live activation.
"""
import json,tempfile
from pathlib import Path
import numpy as np
import torch
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from ..decoupled_hdc_zap import native_audit as baseline
from ..goa_orange_native.native_smoke import _sign
from ..goa_orange_native.role_bridge import open_native_read
from ..goa_orange_reading.reading import LocalReadingSession
from ..goa_orange_reading.role_screen import PreparedRoleSession
from .native_selection import select_native_roles
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def run_owner(seed,root):
    owner=fixture.owner(seed,root)
    owner.ba44_syntax_enabled=True;owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
    owner.life.cfg.ticks_per_token=4;owner.life.cfg.language_full_window=True
    bank=NativeKnowledgeCore(2,Layout());view=CoordinateView(owner,bank);adapter=NKB2GeometryPort(owner,bank,view)
    rng=np.random.default_rng(seed+17);mapping=(6,7);training=[];ticks=0
    try:
        for i,key in enumerate(baseline.A_TRAIN[:2]):
            h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles])
            with owner.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
                row=baseline._train_lesson(owner,None,'stock',key,mapping,1+i,'A')
            status=session.learn_observed(f'actual-{i}') if row['updates'] else 'native_no_update'
            training.append(dict(status=status,ticks=row['ticks'],updates=row['updates'],source=h.fingerprint));ticks+=row['ticks']
        if len(bank.pages)<2:return dict(seed=seed,status='insufficient_acquired_pages',training=training,physical_ticks=ticks)
        p,q=bank.pages[0],bank.pages[-1];desired=(p,q,p)
        code=HarmonicCode.from_fields(bank.layout,[x.code.fields[i] for i,x in enumerate(desired)])
        activation=bank.plan(code,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones)
        reading=LocalReadingSession(bank);rr=tuple(reading.read(code,activation,active=(i,),threshold=.2,limit=2)for i in range(3))
        selection=select_native_roles(adapter,reading,rr,min_gap=.05,activation=activation)
        if not selection.prepared:return dict(seed=seed,status=selection.status,training=training,physical_ticks=ticks)
        keys=tuple(x.key for x in selection.prepared.role_pins)
        expected=tuple(x.key for x in desired)
        if keys!=expected:return dict(seed=seed,status='role_selection_disagreement',expected=expected,selected=keys,training=training,physical_ticks=ticks)
        screen_session=PreparedRoleSession(bank,max_prepared_bytes=len(bank.pages)*(64*8+3*4))
        screens=[screen_session.prepare_role(i,code,activation)for i in range(3)]
        sr=tuple(screen_session.read_screened(s,code,activation,threshold=.2,limit=2).receipt for s in screens)
        screened_selection=select_native_roles(adapter,screen_session,sr,min_gap=.05,activation=activation)
        assert screened_selection.sources==selection.sources and screened_selection.prepared.selection_pin==selection.prepared.selection_pin
        refs=tuple(view.address(k,r)for k,r in zip(keys,ROLES));direct=view.compose(*refs)
        assert direct.h.fingerprint==selection.prepared.source==code.fingerprint
        state=capture_native_checkpoint(owner);fingerprint=bank.fingerprint();cases=[]
        for key in (baseline.A_TRAIN[0],baseline.A_HELD[0]):
            with adapter.open(direct,mode='CB',budget=2,record_dendrites=False) as base_receipt:
                base=baseline._run_free(owner,None,'stock',key,mapping)
            with open_native_read(adapter,selection.prepared,mode='CB',budget=2) as receipts:
                goa=baseline._run_free(owner,None,'stock',key,mapping)
            ticks+=base['ticks']+goa['ticks'];assert _sign(base)==_sign(goa)
            r=receipts[0]
            expected_rows=[(w['position'],d['tick'],d['zone'],d['record'],d['kind'],d['geometry'],d['dose'])for w in base_receipt for d in w['deliveries']]
            actual_rows=[(w.position,d.tick,d.role.zone,d.role.key,d.role.role,d.role.lane_sha,d.dose)for w in r.windows for d in w.exposures]
            assert actual_rows==expected_rows and capture_native_checkpoint(owner)==state and bank.fingerprint()==fingerprint
            cases.append(dict(prompt=base['prompt'],native_trace_exact=True,exact_role_rows=len(actual_rows),effective_joins=r.count_effective_joins,free_tokens=goa['tokens'],finish=goa['finish_reason'],native_ticks=[base['ticks'],goa['ticks']]))
        return dict(seed=seed,status='complete',training=training,physical_ticks=ticks,selected_roles=keys,margins=selection.margins,source_qualified=selection.sources,qualifications=selection.qualification_calls,prepared_selection_exact=True,prepared_numeric_bytes=screen_session.prepared_bytes,selection_payload_bytes=sum(r.counts.payload_bytes_read for r in rr),cases=cases)
    finally:owner.close()


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}));(root/'merges.txt').write_text('#version: 0.2\n')
        rows=[run_owner(seed,root)for seed in (14107,14111)]
    cc=[c for r in rows for c in r.get('cases',())]
    return dict(caveat='Actual tiny Flat and actual acquired pages; known mixed-source cue, not BPE semantics or full organism. Exact transfer of role choice into unchanged RACR. No autonomous evidence of utility.',rows=rows,summary=dict(completed=sum(r['status']=='complete'for r in rows),prepared_selection_exact=sum(bool(r.get('prepared_selection_exact'))for r in rows),roles_selected=sum(len(r.get('selected_roles',()))for r in rows),physical_ticks=sum(r['physical_ticks']for r in rows),exact_traces=sum(c['native_trace_exact']for c in cc),exact_role_rows=sum(c['exact_role_rows']for c in cc),effective_joins=sum(c['effective_joins']for c in cc)))

if __name__=='__main__':print(json.dumps(run(),indent=2))
