"""Optional whole-interpretation trajectory transport on one ExperienceCore.

Uses the actual private immutable A/B read state. A source route must be
current in the owner, and a candidate never supplies a factual orientation.
"""
from dataclasses import dataclass
from ..global_merge.experience_core import ExperienceCore, _current_chart
from ..hkb.alternatives import VERSION
from ..hkb.contract import decode, encode, require, MAX_READ_BYTES
from ..hkb.navigation_frame import _navigate_pinned
from ..hkb.trajectory import Program
from ..purple_vsa2_joint_trajectory_p101.joint_trajectory import JointTrajectory,finish_pinned


@dataclass(frozen=True)
class ExperienceJointFrame:
    generation: str
    frame: JointTrajectory

    @property
    def execution_permitted(self):
        return False

    def wire(self):
        raw=encode(dict(version="purple.experience-joint.v1",generation=self.generation,
                           frame=decode(self.frame.wire(),MAX_READ_BYTES),execution_permitted=False))
        require(len(raw)<=MAX_READ_BYTES,"generated joint frame budget")
        return raw


def read(core,packet,view64,program,path,*,predicates=("sense",),width=256,seed=9413,
         proposal=None,batched=True):
    require(type(core) is ExperienceCore and type(program) is Program
            and type(packet) is bytes and decode(packet).get("version")==VERSION,
            "actual ExperienceCore and alternative packet required")
    generation=core.digest()
    catalog,body,bindings,scope,atlas_pin=core._active()
    key=(predicates,width,seed)
    # Wave15B uses copy-on-write staged RevisionMemory and exact receipt
    # tracking. Consume that same private read path; no parallel cache.
    memory=core._read_memory(body,key)
    # Cached M must belong to the same restored owner, not a stale copy.
    require(memory.owner is body and memory.predicates==tuple(sorted(predicates))
            and memory.width==width and memory.seed==seed,"incompatible cached generation")
    nav=_navigate_pinned(body,packet,catalog,view64,atlas_pin,proposal=proposal)
    route=decode(nav.route,MAX_READ_BYTES)["semantic_spaces"]
    gate=None
    if decode(packet)["scope"]!=scope:
        gate="wrong_scope_navigation"
    elif route["status"]=="routed" and not _current_chart(catalog,body,bindings,route["active"][0]):
        gate="stale_navigation"
    f=finish_pinned(memory,program,packet,path,nav,atlas_pin,batched=batched,gate=gate)
    require(generation==core.digest() and core._active()[0] is catalog
            and core._active()[1] is body and memory.owner is body,
            "experience generation changed during read")
    return ExperienceJointFrame(generation,f)


def current(core,packet,view64,program,path,prior,**kw):
    return (type(prior) is ExperienceJointFrame and prior.generation==core.digest()
            and program.current() and prior==read(core,packet,view64,program,path,**kw))
