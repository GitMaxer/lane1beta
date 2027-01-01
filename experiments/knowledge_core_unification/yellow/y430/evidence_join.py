"""Y430: live-source and physical receipt join, not a native learning claim.

The only capture path executes the stock Y427 adapter on an actual Flat instance.
No imported archive, caller-supplied HMAC or fabricated outcome grants authority.
Preparation observations are diagnostic only. Full-vocabulary quality requires a
separate registered generation adapter and trial scoring contract.
"""
from dataclasses import dataclass
from hashlib import sha256
from fractions import Fraction
import json, random
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import run as native_run
from experiments.knowledge_core_unification.yellow.y427.resonant import make_drive


def _pin(x):
    return sha256(json.dumps(x, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _int(x):
    if type(x) is not int or x<0: raise ValueError('nonnegative exact integer required')
    return x


def _array(d):
    """Native adapter packed array with exact bytes; reject altered shape/dtype."""
    if type(d) is not dict or set(d)!={'shape','dtype','data','sha'}: raise ValueError('invalid native tensor envelope')
    raw=bytes.fromhex(d['data'])
    dtype=np.dtype(d['dtype']); shape=tuple(_int(i) for i in d['shape'])
    if dtype.kind not in 'fiu' or dtype.itemsize not in (1,2,4,8) or len(shape)>4 or not shape or any(i==0 for i in shape) or np.prod(shape,dtype=object)*dtype.itemsize!=len(raw) or sha256(raw).hexdigest()!=d['sha']: raise ValueError('native tensor shape/hash/type mismatch')
    a=np.frombuffer(raw,dtype=dtype).reshape(shape)
    if not np.isfinite(a).all(): raise ValueError('nonfinite native tensor')
    return a


def _dose(a):
    # Exact sum of stored IEEE binary float values; not approximate wall energy.
    return sum((Fraction(float(v)) for v in a.ravel()),Fraction())


def _source_ids(q): return frozenset((q.owner,p[0]) for p in q.pins)


class Cohort:
    """Freeze source-disjoint current HKB packets; revisions cannot masquerade as new sources."""
    def __init__(self,memory,fit,cal,held,*,minimum=4):
        if type(minimum) is not int or minimum<2: raise ValueError('minimum cohort size')
        self.memory=memory; self._packets={}; seen=set(); addresses=set()
        for partition,packets in zip(('fit','cal','held'),(fit,cal,held)):
            packets=tuple(packets)
            if not minimum<=len(packets)<=256: raise ValueError('cohort size')
            for q in packets:
                if type(q) is not QualifiedPacket: raise ValueError('actual QualifiedPacket required')
                q.validate(memory); ids=_source_ids(q)
                if not ids or seen&ids or q.address in addresses: raise ValueError('source leakage or duplicate HKB address')
                seen|=ids; addresses.add(q.address); self._packets[q.address]=(partition,q)
        self.pin=_pin([(part,list(q.address),q.owner,q.generation,q.epoch,q.packet.source_pin,q.packet.h_sha) for part,q in self._packets.values()])

    def validate(self,q):
        if type(q) is not QualifiedPacket or q.address not in self._packets: raise ValueError('not preregistered source cohort')
        partition,current=self._packets[q.address]
        if current!=q: raise ValueError('source/owner/generation changed')
        return partition,q.validate(self.memory)


@dataclass(frozen=True)
class Physical:
    clock: tuple
    input_pin: str
    active: tuple
    drives: tuple
    doses: tuple
    zone_spikes: tuple
    mesh_events: int
    chemistry: tuple


def verify_preparation(result,q,memory,*,prompt,g,budget,arm):
    """Strict artifact consistency (not execution proof); only capture() registers it."""
    packet=q.validate(memory)
    if (result['arm'],result['prompt'],result['source_pin'],result['h_sha'],tuple(result['source_address']),result['source_owner'],result['memory_generation'],tuple(tuple(p) for p in result['source_pins']),result['field_mask'])!=(arm,prompt,packet.source_pin,packet.h_sha,q.address,q.owner,q.generation,q.pins,q.field_mask): raise ValueError('native source/geometry/arm mismatch')
    if not np.array_equal(np.asarray(result['g']),np.asarray(g)) or result['budget']!=budget or result.get('rollback_exact') is not True: raise ValueError('native route/budget/rollback mismatch')
    expected=make_drive(packet,g,budget*(.5 if arm=='both' else 1.),sham=arm=='sham') if arm in ('post','both','sham') else np.zeros((2,128))
    start,end=tuple(result['start']),tuple(result['end']); n=_int(result['physical_ticks'])
    if len(start)!=2 or len(end)!=2 or any(_int(v)!=v for v in start+end) or n<1 or len(result['rows'])!=n or end!=tuple(x+n for x in start): raise ValueError('native clock/row mismatch')
    rows=[]
    for i,r in enumerate(result['rows']):
        clock=(tuple(r['clocks'][0]),tuple(r['clocks'][1])); expected_clock=(tuple(x+i for x in start),tuple(x+i+1 for x in start))
        if clock!=expected_clock or type(r['tick']) is not int: raise ValueError('physical row clock mismatch')
        active=tuple(sorted(_int(z) for z in r['active']))
        columns={int(k):v for k,v in r['columns'].items()}; pyramidal={int(k):v for k,v in r['pyramidal'].items()}
        if not active or len(set(active))!=len(active) or set(active)-{0,1} or len(columns)!=len(r['columns']) or len(pyramidal)!=len(r['pyramidal']) or set(columns)!=set(active) or set(pyramidal)!=set(active): raise ValueError('physical route support mismatch')
        spikes=_array(r['spikes']); mesh=_array(r['mesh_source']); _array(r['mesh']); _array(r['input'])
        if spikes.shape!=(2,1,128) or not np.isin(spikes,[0,1]).all() or mesh.dtype.kind not in 'iu' or int((mesh>=0).sum())!=_int(r['current_events']): raise ValueError('native event/support mismatch')
        zs=tuple(int(s.sum()) for s in spikes)
        if any(zs[z] for z in range(2) if z not in active): raise ValueError('inactive zone spikes')
        doses=[];drives=[]
        for z in active:
            c=columns[z];a=_array(c['drive']);p=pyramidal[z]
            if a.shape!=(1,128) or not np.array_equal(a,expected[z].astype(a.dtype)[None,:]) or np.any(a<0): raise ValueError('realized drive/content differs from route')
            if not np.isclose(float(c['drive_mass']),float(a.sum(dtype=a.dtype)),rtol=0,atol=2e-7): raise ValueError('drive mass receipt mismatch')
            for k in ('basal','v_d','v_a','spikes'):_array(p[k])
            if not np.array_equal(_array(p['spikes']).reshape(-1),spikes[z].reshape(-1)): raise ValueError('pyramidal/frame spike mismatch')
            doses.append((z,_dose(a)));drives.append((z,c['drive']['sha']))
        if not np.isclose(r['delivered_configured_ampa'],sum(columns[z]['drive_mass'] for z in active),rtol=0,atol=1e-10): raise ValueError('native total mass receipt mismatch')
        ch=r['chemistry']; gs=ch['global_state']; atp,ado=gs['atp_mean'],gs['ado']
        if not np.isfinite([atp,ado]).all() or not (0<=atp<=1 and 0<=ado<=1): raise ValueError('chemistry observation missing/invalid')
        rows.append(Physical(clock,r['input']['sha'],active,tuple(drives),tuple(doses),zs,r['current_events'],(float(atp),float(ado))))
    ticks=[r['tick'] for r in result['rows']]
    if any(b!=a+1 for a,b in zip(ticks,ticks[1:])): raise ValueError('nonconsecutive physical event IDs')
    return tuple(rows)

def verify_generation(result,case,case_pin,eos_id):
    """Consistency checks on actual strict native generation evidence.

    This cannot authenticate an imported dictionary; only capture_generation()
    executes the trusted adapter and registers a receipt.
    """
    g=result['generation']
    if g['case_count']!=1 or g['cases_sha256']!=case_pin or g['registered_vocab_count']!=50257 or g['observed_rollout_receipts_verified'] is not True or g['native_rollout_policy']!='raw_argmax_one_beam_no_recovery_no_release' or len(g['rows'])!=1: raise ValueError('actual full-vocabulary generation required')
    row=g['rows'][0]; ticks=_int(g['physical_ticks'])
    if (row['case_id'],row['family_id'])!=(case.case_id,case.family_id) or row['native_surface_verified'] is not True or not ticks or row['physical_ticks']!=ticks or result['generation_physical_ticks']!=ticks or result['physical_ticks']>ticks: raise ValueError('native generation source/tick mismatch')
    raw=row['raw_decisions']; decisions=row['decision_ids']; surface=row['surface_ids']
    if not raw or any(type(v) is not int for v in decisions+surface) or surface!=[v for v in decisions if v!=eos_id] or eos_id in decisions[:-1] or row['decision_count']!=len(raw): raise ValueError('native output ledger mismatch')
    eventless=0; selected=[]; last=-1
    for d in raw:
        if type(d['eventful']) is not bool or not d.get('physical_observation'): raise ValueError('missing actual native decision event')
        phy=d['physical_observation'];start=_int(phy['tick_before']);end=_int(phy['tick_after']); frames=phy['frame_ticks']
        if start<last or end<=start or not frames or any(type(v) is not int for v in frames) or any(y!=x+1 for x,y in zip(frames,frames[1:])):raise ValueError('invalid native decision physical clock')
        last=end
        if d['eventful']:
            if d['vocabulary']!=50257 or d['raw_eos']['available'] is not True or d['raw_eos']['winner_token_id']!=d['argmax']: raise ValueError('full native decoder evidence mismatch')
            if d['selected'] is not None:
                if d['selected']!=d['argmax']:raise ValueError('native selected token differs from argmax')
                selected.append(d['selected'])
        else:
            eventless+=1
            if d['selected'] is not None:raise ValueError('eventless decision selected token')
    if selected!=decisions:raise ValueError('native decision ledger differs from selected events')
    eos=bool(decisions and decisions[-1]==eos_id); exact=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case.accepted}
    quality=int(exact and eos and not eventless)
    if (row['finish_reason']=='learned_eos')!=eos or row['learned_eos'] is not eos or row['content_exact'] is not exact or row['completed_correct'] is not bool(quality) or row['eventless_decisions']!=eventless:raise ValueError('native quality receipt mismatch')
    pin=row['observed_receipt_sha256']
    if type(pin) is not str or len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin):raise ValueError('missing native distribution observation pin')
    return quality,ticks,pin


@dataclass(frozen=True)
class Receipt:
    serial: int
    study: str
    owner: str
    cohort_pin: str
    partition: str
    address: tuple
    source_pin: str
    h_sha: str
    seed: int
    baseline_sha: str
    rng_sha: str
    zone_atp: tuple
    zone_ado: tuple
    prompt: str
    ids: tuple
    route_mode: str
    g: tuple
    budget: float
    arm: str
    full_support: bool
    rows: tuple
    raw_sha: str
    quality: int | None = None
    generation_ticks: int | None = None
    generation_pin: str | None = None
    controller_plan: str | None = None


@dataclass(frozen=True)
class Contrast:
    valid: bool
    reason: str
    pair: tuple
    learned_credit: bool = False
    utility_delta: float | None = None
    gain_gradient: tuple | None = None


class LiveJoin:
    """Evidence ledger for actual Y427 preparation; all matches remain diagnostic.

    This class takes only exact Flat + real HKB; it executes the adapter itself.
    It does not defend against monkeypatching the trusted Python process. The
    same owner is restored and reused; matched arms are paired repeats, not
    independent organisms. Expanded independent owners need separate studies.
    """
    def __init__(self,cohort,core,*,study,owner,capacity=128):
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
        if type(cohort) is not Cohort or type(core) is not Flat or type(study) is not str or not study or type(owner) is not str or not owner or type(capacity) is not int or not 8<=capacity<=4096: raise ValueError('explicit actual owner, cohort and capacity required')
        self._cohort=cohort;self._core=core;self.study=study;self.owner=owner;self.capacity=capacity;self._issued={};self._used=set();self._cases={};self._captured_plans={}

    def _state(self):
        import torch
        from ziwago.organism.trainer_handoff import data_sha256
        c=self._core
        rng=(bytes(torch.random.get_rng_state().numpy()),repr(random.getstate()),np.random.get_state()[0],np.random.get_state()[1].tobytes(),int(np.random.get_state()[2]),int(np.random.get_state()[3]),float(np.random.get_state()[4]))
        atp=tuple(float(v) for v in c.chemistry.zone_atp.detach().cpu().numpy());ado=tuple(float(v) for v in c.chemistry.zone_ado.detach().cpu().numpy())
        if len(atp)!=2 or len(ado)!=2 or not all(np.isfinite(v) and 0<=v<=1 for v in atp+ado): raise ValueError('invalid native initial zone chemistry')
        return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={})),data_sha256(rng),atp,ado

    def capture(self,q,*,prompt,g,budget,arm,route_mode):
        if len(self._issued)>=self.capacity: raise ValueError('capture capacity exhausted')
        if route_mode not in ('adaptive','fixed','chemical_frozen','sham','stock') or arm not in ('pre','post','both','sham','stock'): raise ValueError('explicit route mode and arm')
        if type(prompt) is not str or not prompt or not np.isfinite(budget) or budget<=0: raise ValueError('prompt/dose')
        if (route_mode=='stock')!=(arm=='stock') or (route_mode=='sham')!=(arm=='sham'): raise ValueError('incompatible declared mode')
        partition,packet=self._cohort.validate(q);before=self._state(); seed=_int(self._core.seed)
        gains=np.asarray(g,dtype=float)
        if gains.shape!=(2,) or not np.isfinite(gains).all() or np.any(gains<0) or np.any(gains>1): raise ValueError('only explicit two-zone gains supported')
        result=native_run(self._core,prompt,q,self._cohort.memory,gains,budget,arm)
        if self._state()!=before or self._core.seed!=seed: raise ValueError('native owner/state/RNG rollback mismatch')
        rows=verify_preparation(result,q,self._cohort.memory,prompt=prompt,g=gains,budget=budget,arm=arm)
        self._cohort.validate(q)
        # A nonzero source coordinate must survive g before any sham permutation.
        full=bool(np.all(make_drive(packet,gains,budget)[packet.h().reshape(2,128)>0]>0))
        receipt=Receipt(len(self._issued),self.study,self.owner,self._cohort.pin,partition,q.address,q.packet.source_pin,q.packet.h_sha,seed,*before,prompt,tuple(result['ids']),route_mode,tuple(gains),float(budget),arm,full,rows,_pin(result))
        self._issued[receipt.serial]=receipt
        return receipt

    def register_generation_cases(self, bindings):
        """Preregister exact evaluator references before any capture. No held updates."""
        from ziwago.evaluation.native_generation_probe import GenerationCase
        from ziwago.organism.trainer_handoff import data_sha256
        from dataclasses import asdict
        if self._issued or self._cases: raise ValueError('generation evaluator must be preregistered')
        cases={}
        for q,case in bindings:
            self._cohort.validate(q)
            if type(case) is not GenerationCase or case.case_id!=q.address[5] or q.address in cases or not case.accepted or not all(type(v) is str and v.strip() for v in case.accepted): raise ValueError('exact source-specific generation case required')
            cases[q.address]=(case,data_sha256([asdict(case)]))
        if set(cases)!=set(self._cohort._packets): raise ValueError('complete preregistered cohort references required')
        self._cases=cases

    def capture_generation(self,q,*,controller,plan,budget):
        """Use an issued Y426 plan and the actual Y429 native generation adapter.

        Plan provenance is checked, not caller mode labels. Adaptation is never
        automatically performed; pair credit is passed separately after qualification.
        """
        import torch
        from experiments.knowledge_core_unification.yellow.y426.adaptive_g import Controller, Plan, pin_h
        from experiments.knowledge_core_unification.yellow.y429.generation import run as native_generation
        from ziwago.organism.trainer_handoff import data_sha256
        if len(self._issued)>=self.capacity: raise ValueError('capture capacity exhausted')
        if type(controller) is not Controller or type(plan) is not Plan or controller._plans.get(plan.pin)!=plan or plan.g_generation!=controller.generation or plan.study_id!=controller.study_id or plan.state_pin!=__import__('hashlib').sha256(json.dumps(controller.state.tobytes().hex(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(): raise ValueError('current issued controller plan required')
        partition,packet=self._cohort.validate(q);before=self._state();seed=_int(self._core.seed)
        t=plan.trial; case,case_pin=self._cases[q.address]
        if (t.source,t.revision,t.context,t.owner,t.snapshot,t.h_pin,t.start)!=(packet.source_pin,q.generation,q.address[1],self.owner,before[0],pin_h(packet.h().reshape(-1)),int(self._core.chemistry.tick)): raise ValueError('controller plan lacks current source/state/geometry binding')
        if (t.atp,t.ado)!=(float(np.mean(before[2])),float(np.mean(before[3]))): raise ValueError('controller plan chemistry not measured from native owner')
        if plan.status not in ('selected','intervention') or tuple(sorted(plan.zones))!=(0,1) or plan.mode not in ('adaptive','fixed','chemical_frozen','sham'): raise ValueError('full two-zone route required')
        gains=np.asarray([plan.weights[plan.zones.index(z)] for z in range(2)],dtype=float)
        if gains.shape!=(2,) or not np.isfinite(gains).all() or np.any(gains<=0) or not np.isclose(gains.sum(),1,rtol=0,atol=1e-12):raise ValueError('invalid controller route gains')
        ids=tuple(self._core.encode_text(case.prompt))
        if t.stimulus!=_pin((case.prompt,ids)): raise ValueError('controller stimulus does not match native input')
        raw=make_drive(packet,gains,budget)
        if not np.all(raw[packet.h().reshape(2,128)>0]>0):raise ValueError('partial field not authorized')
        n=np.random.get_state();rng_pin=data_sha256((torch.random.get_rng_state(),(n[0],n[1].tolist(),*n[2:]),random.getstate()))
        # Same POST architecture in every mode; sham alters g, not facet coordinates.
        result=native_generation(self._core,case,q,self._cohort.memory,seed,'post',budget=budget,drive_override=raw)
        if (result['seed'],result['baseline_sha'],result['rng_sha'])!=(seed,before[0],rng_pin) or self._state()!=before:raise ValueError('native generation seed/state/RNG mismatch')
        diagnostic=dict(result,prompt=case.prompt,g=gains.tolist(),ids=self._core.encode_text(case.prompt))
        rows=verify_preparation(diagnostic,q,self._cohort.memory,prompt=case.prompt,g=gains,budget=budget,arm='post')
        quality,ticks,pin=verify_generation(result,case,case_pin,self._core.eos_token_id)
        if t.ticks!=ticks: raise ValueError('actual native generation physical budget differs from trial')
        self._cohort.validate(q)
        receipt=Receipt(len(self._issued),self.study,self.owner,self._cohort.pin,partition,q.address,packet.source_pin,packet.h_sha,seed,*before,case.prompt,tuple(diagnostic['ids']),plan.mode,tuple(gains),float(budget),'post',True,rows,_pin(result),quality,ticks,pin,plan.pin)
        self._issued[receipt.serial]=receipt; self._captured_plans[receipt.serial]=(controller,plan)
        return receipt

    def compare(self,q,a,b):
        partition,packet=self._cohort.validate(q)
        if any(type(x) is not Receipt or self._issued.get(x.serial)!=x or x.serial in self._used for x in (a,b)) or a.serial==b.serial: raise ValueError('unissued, stale or replayed receipt')
        pair=(a.serial,b.serial)
        def finish(valid,reason):
            self._used.update(pair);return Contrast(valid,reason,pair)
        fields=('study','owner','cohort_pin','partition','address','source_pin','h_sha','seed','baseline_sha','rng_sha','zone_atp','zone_ado','prompt','ids','budget')
        if any(getattr(a,f)!=getattr(b,f) for f in fields) or (a.partition,a.address,a.source_pin,a.h_sha)!=(partition,q.address,packet.source_pin,packet.h_sha): return finish(False,'source_seed_state_or_stimulus_mismatch')
        if not a.full_support or not b.full_support: return finish(False,'incomplete_field_support')
        if len(a.rows)!=len(b.rows) or any((x.clock,x.input_pin,x.active)!=(y.clock,y.input_pin,y.active) for x,y in zip(a.rows,b.rows)): return finish(False,'unmatched_physical_route_or_input')
        # Exact IEEE stored dose per tick; not aggregated approximate matching.
        if any(sum((v for _,v in x.doses),Fraction())!=sum((v for _,v in y.doses),Fraction()) for x,y in zip(a.rows,b.rows)): return finish(False,'unmatched_realized_tick_dose')
        if not any(v>0 for row in a.rows for _,v in row.doses):return finish(False,'no_delivered_native_intervention')
        if not all(sum(x.zone_spikes)>0 and sum(y.zone_spikes)>0 for x,y in zip(a.rows,b.rows)): return finish(False,'missing_physical_response')
        if a.route_mode==b.route_mode or not any(x.drives!=y.drives for x,y in zip(a.rows,b.rows)):return finish(False,'no_distinct_control_intervention')
        # Crucial: preparation has NO quality signal; chemistry and spike-count changes cannot authorize plasticity.
        if a.quality is None or b.quality is None: return finish(True,'matched_diagnostic_only_no_quality_outcome')
        if not a.controller_plan or not b.controller_plan or a.generation_ticks!=b.generation_ticks: return finish(False,'generation_budget_or_controller_plan_mismatch')
        if partition!='fit': return finish(True,'held_or_cal_generation_diagnostic_only')
        if a.route_mode!='adaptive' or b.route_mode not in ('fixed','sham') or a.g==b.g: return finish(False,'no_learned_route_control')
        self._used.update(pair);return Contrast(True,'same_owner_generation_diagnostic_only',pair,False,float(a.quality-b.quality))


def compare_cross_owner(left,q,a,right,b):
    """Qualify genuine Y426 adaptive/sham FIT plan pair on distinct actual owners.

    Return evidence of a matched quality contrast; caller still needs to commit
    controller transaction. No public archive can enter either live ledger.
    """
    if type(left) is not LiveJoin or type(right) is not LiveJoin or left is right or left._core is right._core or left.owner==right.owner: raise ValueError('distinct disposable actual owners required')
    part,pkt=left._cohort.validate(q);right._cohort.validate(q)
    if left._cohort.pin!=right._cohort.pin or left.study!=right.study: raise ValueError('study/cohort mismatch')
    for join,x in ((left,a),(right,b)):
        if type(x) is not Receipt or join._issued.get(x.serial)!=x or x.serial in join._used or x.serial not in join._captured_plans: raise ValueError('missing current live controller receipt')
    # Once both exact issued receipts enter comparison, consume them even on a failed gate.
    left._used.add(a.serial);right._used.add(b.serial)
    ca,pa=left._captured_plans[a.serial]; cb,pb=right._captured_plans[b.serial]
    if ca is not cb or ca._registered.get(pa.trial.pair)!=(pa.trial,pb.trial) or ca._plans.get(pa.pin)!=pa or ca._plans.get(pb.pin)!=pb or pa.g_generation!=ca.generation or pb.g_generation!=ca.generation: raise ValueError('unregistered or stale controller pair')
    if (pa.mode,pb.mode)!=('adaptive','sham') or pa.feature!=pb.feature or pa.cost!=pb.cost or pa.eligible!=pb.eligible or pa.trial.pair!=pb.trial.pair or a.g==b.g: raise ValueError('unmatched adaptive/sham route contrast')
    fields=('study','cohort_pin','partition','address','source_pin','h_sha','seed','baseline_sha','rng_sha','zone_atp','zone_ado','prompt','ids','budget','generation_ticks')
    if any(getattr(a,f)!=getattr(b,f) for f in fields) or (a.partition,a.address,a.source_pin,a.h_sha)!=(part,q.address,pkt.source_pin,pkt.h_sha): raise ValueError('unmatched source, seed, state, stimulus, or generation ticks')
    if part!='fit' or not a.full_support or not b.full_support or a.quality is None or b.quality is None: raise ValueError('only full support FIT generation may supply credit')
    if not a.rows or len(a.rows)!=len(b.rows) or any((x.clock,x.input_pin,x.active)!=(y.clock,y.input_pin,y.active) for x,y in zip(a.rows,b.rows)): raise ValueError('physical route/input mismatch')
    if any(sum((v for _,v in x.doses),Fraction())!=sum((v for _,v in y.doses),Fraction()) for x,y in zip(a.rows,b.rows)):raise ValueError('unmatched actual tick dose')
    if not any(v>0 for row in a.rows for _,v in row.doses) or not all(sum(x.zone_spikes)>0 and sum(y.zone_spikes)>0 for x,y in zip(a.rows,b.rows)) or not any(x.drives!=y.drives for x,y in zip(a.rows,b.rows)): raise ValueError('no realized distinct physical intervention/response')
    # Same full support can differ in amplitudes. Use *realized* fractions, not
    # binary selected occupancy (which would incorrectly produce zero here).
    def fractions(r):
        d=[sum((v for row in r.rows for z0,v in row.doses if z0==z),Fraction()) for z in range(2)]
        return tuple(v/sum(d) for v in d)
    fa,fb=fractions(a),fractions(b)
    if fa==fb:raise ValueError('no realized gain allocation contrast')
    reward=float(a.quality-b.quality)
    grad=reward*np.outer(np.asarray([float(x-y) for x,y in zip(fa,fb)]),np.asarray(pa.feature))
    return Contrast(True,'cross_owner_fit_generation_quality_available', (a.serial,b.serial),True,reward,tuple(tuple(float(v) for v in row) for row in grad))
