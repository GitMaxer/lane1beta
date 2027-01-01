from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import Observation as CAL
if __package__:
 from .physio_cover import Observation,choose_pair,temporal_feasibility
else:
 from physio_cover import Observation,choose_pair,temporal_feasibility

@pytest.fixture(scope='module')
def fx():
 w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501)
 qs=[QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient')) for s in sorted(w.states)]
 h=np.arange(64,dtype=np.float32);h[0]=-0.;h.flags.writeable=False
 mp=PhysicalMap.contiguous();top=Topology('fixed',(1,)*8,());q=qs[0];j=JoinPin.capture(h,q,m,mp,top)
 cal=tuple(CAL(q,m,'g'+str(i)) for i,q in enumerate(qs[1:9]))
 return h,q,m,j,mp,top,cal


def obs(**kw):
 return replace(Observation('owner',1,'baseline',1,'awake',.9,.05,(.95,.85),(.01,.1),(0,1),(3,4),2,'frame','synthetic'),**kw)

def go(fx,o,**kw):
 h,q,m,j,mp,top,cal=fx
 args=dict(expected_owner='owner',expected_seed=1,expected_baseline='baseline',expected_tick=1,budget=8)
 args.update(kw)
 return choose_pair(h,q,m,j,mp,top,cal,o,**args)


def test_actual_hkb_and_synthetic_regional_chemistry(fx):
 h,q,*_=fx;hb=h.tobytes();pb=q.packet.payload
 r=go(fx,obs());assert r.common_budget==8 and r.adaptive.status==r.frozen.status=='configured_only' and r.adaptive.support_complete and r.frozen.support_complete and r.matched_cost
 assert r.adaptive.gains!=r.frozen.gains and not r.delivery_permitted
 for c in (r.adaptive,r.frozen):
  a=np.frombuffer(c.drive,dtype='<f8');assert np.count_nonzero(a)==np.count_nonzero(q.packet.h()) and abs(a.sum()-.9)<1e-12
 assert hb==h.tobytes() and pb==q.packet.payload


@pytest.mark.parametrize('which',['low','ado','phase','budget'])
def test_metabolic_controls_frozen_cannot_bypass(fx,which):
 o=obs()
 if which=='low':o=obs(atp_mean=.2,zone_atp=(.2,.2))
 elif which=='ado':o=obs(ado_global=.9,zone_ado=(.8,.9))
 elif which=='phase':o=obs(phase='nrem')
 r=go(fx,o,budget=0 if which=='budget' else 8);assert r.adaptive.status==r.frozen.status=='refused' and r.adaptive.drive is r.frozen.drive is None


def test_midrange_shared_budget_and_full_cover_refusal(fx):
 r=go(fx,obs(atp_mean=.5,zone_atp=(.6,.4)));assert r.common_budget==4 and not r.delivery_permitted
 assert r.adaptive.status==r.frozen.status=='refused'


def test_no_invented_regional_archive(fx):
 o=obs(scope='archive_global',zone_atp=None,zone_ado=None);r=go(fx,o)
 assert r.scope=='archive_global' and not r.delivery_permitted
 with pytest.raises(ValueError):obs(scope='archive_global')


def test_contradictory_state_and_stale_tick(fx):
 with pytest.raises(ValueError):obs(atp_mean=.6)
 with pytest.raises(ValueError):obs(active=(0,),spikes=(0,4))
 with pytest.raises(ValueError):go(fx,obs(tick=0))
 with pytest.raises(ValueError):go(fx,obs(owner='foreign'))
 with pytest.raises(ValueError):go(fx,obs(baseline='other'))


def test_observed_event_distinct_from_geometry(fx):
 quiet=obs(spikes=(0,0),mesh_events=0);r=go(fx,quiet)
 assert r.adaptive.support_complete and r.observed_event_columns==() and r.physical_status=='missing_current_event_support' and not r.delivery_permitted
 active=obs(spikes=(3,0),mesh_events=2);v=go(fx,active);assert v.observed_event_columns==(0,) and v.required_columns==(0,1) and not v.delivery_permitted


def test_neutral_parity(fx):
 r=go(fx,obs(atp_mean=1.,ado_global=0.,zone_atp=(1.,1.),zone_ado=(0.,0.)))
 assert r.adaptive.gains==r.frozen.gains and r.adaptive.drive==r.frozen.drive


def test_missing_or_duplicate_temporal_observation_refused():
 with pytest.raises(ValueError):temporal_feasibility([], [obs()], slots=3)
 with pytest.raises(ValueError):temporal_feasibility([], [obs(),obs(),obs()],slots=3)
