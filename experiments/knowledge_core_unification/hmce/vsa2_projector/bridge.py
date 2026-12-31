"""Non-authoritative interfaces to the in-flight HMCE2/HKB contracts.

Imports of those branches are deferred: this experimental PR remains based on
main and does not copy their implementation. Contract adapters require explicit
caller evidence, never turn a prediction into an observation.
"""
from __future__ import annotations

import json
from ..schema import LABELS, INDEX
from .projector import Proposal


def router_sidecar(proposal: Proposal):
    """JSON-ready semantic router sidecar. Retain the complete triangle and mask."""
    return dict(version="vsa2.typing.candidate.v1", schema_sha=proposal.schema_sha,
                authority="candidate_only", labels=list(LABELS),
                known=list(proposal.known),
                micro={k:list(v) for k,v in proposal.weights().items()},
                signed_cue64=list(proposal.signed_cue64()),
                level_predictions={k:proposal.level_prediction[i] for i,k in enumerate(LABELS)
                                   if proposal.level_prediction[i] is not None},
                calibration_group_risk={k:proposal.calibration_risk[i] for i,k in enumerate(LABELS)
                                        if proposal.known[i]},
                reasons=list(proposal.reason))


def _observed_subset(proposal, observed_levels, reliability=None):
    if not set(observed_levels)<=set(proposal.weights()):
        raise ValueError("externally observed levels must belong to proposed facets")
    if any(type(v) is not int or not 0<=v<64 for v in observed_levels.values()):
        raise ValueError("observed ordinal must be explicit integer 0..63")
    if reliability is not None and set(reliability)!=set(observed_levels):
        raise ValueError("external reliability must cover the selected levels")


def candidate_query(proposal: Proposal, *, scope, context, time, provenance,
                    orientations, observed_levels=None):
    """HKB query only, not HKB Event/Fact. Caller supplies grounded role paths.

    v1 retains all proposed triads. v2 selects only proposed axes with explicit
    independently observed levels, and never uses level_prediction.
    """
    from ...hkb.contract import Query, QUERY, SPATIAL_QUERY
    weights = proposal.weights()
    if observed_levels is not None:
        _observed_subset(proposal,observed_levels)
        weights = {k:weights[k] for k in observed_levels}
    # HKB cue64 has salience semantics, not signed polarity; use non-neutral mass.
    cue = [1-weights[k][1] if k in weights else 0. for k in LABELS]
    payload=dict(version=QUERY if observed_levels is None else SPATIAL_QUERY,
                 scope=scope,context=context,time=time,provenance=provenance,
                 cue64=cue,micro={k:list(v) for k,v in weights.items()},uncertain=True,
                 orientations=orientations)
    if observed_levels is not None: payload["levels"]=dict(observed_levels)
    return Query.parse(json.dumps(payload,allow_nan=False).encode())


def candidate_typed64(proposal: Proposal, *, observed_levels, observed_reliability):
    """Local HMCE2 codec input for review, not evidence or a memory-write grant.

    Only the explicitly selected subset gets a level. Caller supplies reliability
    independently; the calibration risk is never substituted for reliability.
    """
    from ..vsa2_microzones.geometry import Typed64
    from ...microfield.geometry import Microfield
    _observed_subset(proposal,observed_levels,observed_reliability)
    field=Microfield.from_weights({k:proposal.weights()[k] for k in observed_levels})
    return Typed64.from_microfield(field,dict(observed_levels),dict(observed_reliability))


def adaptive_navigation(catalog, view64, context, *, proposal=None, budget=2):
    """Separate an observed numerical VSA cue from optional typed candidates.

    No flattening/guessing HKB codec; no existing category ID is reassigned.
    The caller must pass the actual observation view, not a predicted identity
    or a signed salience vector recast as an observation.
    """
    from .semantic_atlas import Catalog
    if type(catalog) is not Catalog or (proposal is not None and type(proposal) is not Proposal):
        raise ValueError("explicit catalog and optional complete typing proposal required")
    route=catalog.route(view64,context,budget=budget)
    return {"version":"vsa2.adaptive-navigation.v1","authority":"candidate_only",
            "semantic_spaces":catalog.wire(route),
            "typing":None if proposal is None else router_sidecar(proposal)}


def grounded_navigation(catalog, grounding, view64, context, *, key=None,
                        proposal=None, roles=(), budget=2):
    """Read-only candidate frame; current cue, acquired and inferred lanes split.

    Not an HKB read packet, Event, Fact, or factual authority. The caller still
    owns observed ordinal/triad source evidence and the actual HKB authority.
    """
    from dataclasses import asdict
    from .grounding import Grounding, Key
    if type(grounding) is not Grounding or grounding.namespace != catalog.namespace:
        raise ValueError("compatible experimental grounding required")
    if key is not None and (type(key) is not Key or key.context != context):
        raise ValueError("same-context grounding key required")
    nav=adaptive_navigation(catalog,view64,context,proposal=proposal,budget=budget)
    acquired=None if key is None else grounding.read(catalog,key)
    if acquired is not None and acquired["address"] is not None:
        acquired=dict(acquired,address=asdict(acquired["address"]))
    roles=tuple(roles)
    return {"version":"vsa2.grounded-navigation.v1","authority":"candidate_only",
            "current_cue64":list(view64),"navigation":nav,
            "acquired_candidate":acquired,
            "inferred_candidate":catalog.infer(view64,context,roles) if roles else None,
            "factual_authority":None,"memory_write_grant":False,
            "catalog_digest":catalog.digest(),"grounding_digest":grounding.digest()}


def resonant_navigation(catalog,memory,view64,context,state,*,key=None,proposal=None,roles=(),budget=2):
    """Experimental candidate frame for future dendritic/MESH consumers.

    No native readout or HKB write. Explicitly defer when energy policy blocks
    access; never replace a blocked 512D recall by a truncated 256D answer.
    """
    from dataclasses import asdict
    from .resonant_binding import ResonantMemory,MetabolicState
    from .grounding import Key
    from .semantic_atlas import _vec
    if (type(memory) is not ResonantMemory or memory.namespace!=catalog.namespace
            or memory.context!=context or type(state) is not MetabolicState):
        raise ValueError("compatible resonant memory and resource policy required")
    if key is not None and (type(key) is not Key or key.context!=context):
        raise ValueError("same-context memory key")
    point=_vec(view64)
    if proposal is not None and type(proposal) is not Proposal:
        raise ValueError("complete typing proposal required")
    permitted=state.ceiling()>0
    nav=adaptive_navigation(catalog,point,context,proposal=proposal,budget=budget) if permitted else None
    acquired=None if key is None else memory.read(catalog,key,state)
    if acquired is not None and acquired["address"] is not None:
        acquired=dict(acquired,address=asdict(acquired["address"]))
    roles=tuple(roles)
    return {"version":"vsa2.resonant-navigation.v1","authority":"candidate_only",
            "current_cue64":list(point),"navigation":nav,
            "navigation_status":"candidate" if permitted else "deferred_metabolic_budget",
            "typing":None if proposal is None else router_sidecar(proposal),
            "acquired_candidate":acquired,
            "inferred_candidate":catalog.infer(point,context,roles) if roles and permitted else None,
            "metabolic_policy":{**asdict(state),"width_ceiling":state.ceiling(),"physical_energy_measured":False},
            "dimensions":{"cue_coordinate_width":64,"microzone_barycentric_coordinates":3,
                          "microzone_affine_dimension":2,"codec_width_ceiling":state.ceiling(),
                          "intrinsic_chart_dimension":None},
            "factual_authority":None,"memory_write_grant":False,
            "catalog_digest":catalog.digest(),"memory_digest":memory.digest()}


def intrinsic_navigation(profile,view64,state):
    """Versioned evidence-profile candidate; rank is not codec width.

    No native authority and no lossy replacement of the original cue.
    Stage 4 metabolic budget gates detached candidate computation only.
    """
    from .intrinsic import Profile
    from .resonant_binding import MetabolicState
    from .semantic_atlas import _vec
    if type(profile) is not Profile or type(state) is not MetabolicState:
        raise ValueError("qualified profile and explicit metabolic state required")
    x=_vec(view64);ceiling=state.ceiling()
    candidate=profile.route(x) if ceiling else {"status":"deferred_metabolic_budget","label":None}
    advisory=profile.project(candidate["label"],x) if candidate["label"] is not None else None
    return {"version":"vsa2.intrinsic-candidate.v1","current_cue64":list(x),
            "candidate":candidate,"advisory_projection":advisory,"profile_sha":profile.digest(),
            "dimensions":{"mathematical_cue_width":64,"codec_width_ceiling":ceiling,
                          "microzone_affine_dimension":2,
                          "profile_linear_rank":None if advisory is None else advisory["width"]},
            "physical_energy_measured":False,"factual_authority":None,"memory_write_grant":False}


def composition_navigation(catalog,topology,cues,target,state,context):
    """Experimental candidate bridge over exact currently active atlas frames.

    Historical operators remain accessible through Topology.historical; a
    retired chart cannot silently participate in a new live candidate.
    """
    from .composition import chart_frame,Frame
    from .composition_topology import Topology,Cue
    from .semantic_atlas import Catalog
    if type(catalog) is not Catalog or type(topology) is not Topology or catalog.namespace!=topology.namespace:
        raise ValueError("matching atlas/topology namespace")
    known={chart_frame(catalog,ref) for ref in catalog.active()}
    cues=tuple(cues)
    if type(target) is not Frame or target not in known or any(type(c) is not Cue or c.frame not in known for c in cues):
        return {"status":"frame_not_active","point":None,"memory_write_grant":False,"factual_authority":None}
    result=topology.navigate(cues,target,state,context)
    for digest in result.get("operators",()):
        sig=topology.historical(digest).signature
        if not {sig.left,sig.right,sig.target}.issubset(known):
            return {"status":"route_frame_not_active","point":None,"memory_write_grant":False,"factual_authority":None}
    return {**result,"catalog_digest":catalog.digest(),"version":"vsa2.composition-candidate.v1"}


def composition_from_memory(catalog,topology,memory,keys,target,state,context):
    """Use Stage 4 acquired coordinate readbacks only; no inferred writes."""
    from .composition import chart_frame
    from .composition_topology import Cue
    from .resonant_binding import ResonantMemory,MetabolicState
    from .grounding import Key
    if type(memory) is not ResonantMemory or memory.namespace!=catalog.namespace or memory.context!=context or type(state) is not MetabolicState:
        raise ValueError("compatible memory required")
    keys=tuple(keys)
    if not 1<=len(keys)<=8 or len(set(keys))!=len(keys) or any(type(k) is not Key or k.context!=context for k in keys):
        raise ValueError("bounded distinct acquired keys")
    before=memory.digest();cues=[];reads=[]
    for key in keys:
        read=memory.read(catalog,key,state)
        reads.append({"status":read["status"],"width":read.get("width",read.get("required_width"))})
        if read["status"]!="candidate":
            return {"status":read["status"],"point":None,"memory_write_grant":False,"factual_authority":None,"memory_digest":before,"reads":reads}
        cues.append(Cue(chart_frame(catalog,read["address"].chart),read["point"],read["source_sha"]))
    out=composition_navigation(catalog,topology,cues,target,state,context)
    if memory.digest()!=before:raise RuntimeError("composition modified acquired memory")
    return {**out,"memory_digest":before,"reads":reads}
