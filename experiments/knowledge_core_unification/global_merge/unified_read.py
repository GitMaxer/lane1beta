"""Wave14 detached A/B reader: candidate navigation, witnessed memory, and trajectory.
No candidate can authorize a fact; no role or answer is inferred from a chart ID.
The output is research content, not a physical read input or an execution grant.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import decode, encode, require, SPATIAL_QUERY, MAX_READ_BYTES
from ..hkb.navigation_frame import navigate_read, _navigate_pinned, candidate_tree
from ..hkb.trajectory import travel, Program
from ..hkb.superposition import Memory

@dataclass(frozen=True)
class UnifiedFrame:
    query_sha: str
    atlas: str
    memory: str
    theta: str
    status: str
    navigation: bytes
    trajectory: bytes | None
    execution_permitted: bool = field(default=False,init=False)

    def wire(self):
        nav=candidate_tree(decode(self.navigation, MAX_READ_BYTES))
        traj=None if self.trajectory is None else candidate_tree(decode(self.trajectory, MAX_READ_BYTES))
        raw=encode(dict(version="ukc.unified-read.v1",query_sha=self.query_sha,
                           atlas=self.atlas,memory=self.memory,theta=self.theta,status=self.status,
                           navigation=nav,trajectory=traj,
                           execution_permitted=False))
        require(len(raw)<=MAX_READ_BYTES,"generated unified frame budget")
        return raw


def _finish_pinned(memory,program,packet,path,nav,atlas_pin):
    """Internal candidate read from an already pinned A snapshot."""
    require(type(memory) is Memory and type(program) is Program and type(packet) is bytes,
            "typed memory/program/packet")
    m_pin=memory.generation
    theta_pin=program.digest
    observed_epoch=memory.owner._atlas.epoch
    calibration_epoch=program.calibration._atlas.epoch
    route=decode(nav.route,MAX_READ_BYTES)["semantic_spaces"]
    status=route["status"]
    trajectory=None
    if not memory.current() or not program.current():
        status="stale"
    elif not memory.content_current():
        status="interference"
    elif status=="routed":
        if decode(packet).get("version")!=SPATIAL_QUERY:
            status="joint_trajectory_unsupported"
        else:
            t=travel(memory,program,packet,path)
            require(t.facts==nav.joint.facts,"inconsistent factual lanes")
            status=t.status
            trajectory=t.wire()
    require(nav.atlas_digest==atlas_pin and m_pin==memory.generation
            and theta_pin==program.digest and observed_epoch==memory.owner._atlas.epoch
            and calibration_epoch==program.calibration._atlas.epoch,
            "generation changed during read")
    return UnifiedFrame(sha256(packet).hexdigest(),atlas_pin,m_pin,theta_pin,status,nav.wire(),trajectory)


def read(memory, program, packet, catalog, view64, path, *, proposal=None):
    """Use actual A route as candidate gate. Public A snapshot is checked.

    Correlated alternatives remain in the joint frame, never silently fed
    to a single-query HKB-04 trajectory. No candidate supplies fact authority.
    """
    require(type(memory) is Memory and type(program) is Program and type(packet) is bytes,
            "typed memory/program/packet")
    atlas_pin=catalog.digest()
    observed_epoch=memory.owner._atlas.epoch
    calibration_epoch=program.calibration._atlas.epoch
    nav=_navigate_pinned(memory.owner,packet,catalog,view64,atlas_pin,proposal=proposal)
    f=_finish_pinned(memory,program,packet,path,nav,atlas_pin)
    require(atlas_pin==catalog.digest() and observed_epoch==memory.owner._atlas.epoch
            and calibration_epoch==program.calibration._atlas.epoch,"generation changed during read")
    return f


def current(memory,program,packet,catalog,view64,path,prior,*,proposal=None):
    return (type(prior) is UnifiedFrame and memory.current() and program.current()
            and memory.content_current() and prior==read(memory,program,packet,catalog,view64,path,proposal=proposal))
