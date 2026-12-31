"""Opt-in Wave14 A/B handoff using tangent M. No live reader modification."""
from dataclasses import dataclass
from hashlib import sha256
import math
from ..global_merge.unified_read import UnifiedFrame
from ..hkb.contract import decode,encode,require,SPATIAL_QUERY
from ..hkb.navigation_frame import navigate_read
from ..hkb.trajectory import Program
from .memory import TangentMemory
from .trajectory import travel

def read(memory,program,packet,catalog,view64,path,*,proposal=None):
    require(type(memory)is TangentMemory and type(program)is Program and type(packet)is bytes,
            "typed memory/program/packet")
    atlas_pin=catalog.digest();m_pin=memory.generation;theta_pin=program.digest
    observed_epoch=memory.owner._atlas.epoch;calibration_epoch=program.calibration._atlas.epoch
    nav=navigate_read(memory.owner,packet,catalog,view64,proposal=proposal)
    status=decode(nav.route)["semantic_spaces"]["status"];trajectory=None
    if not memory.current() or not program.current():status="stale"
    elif not memory.content_current():status="interference"
    elif status=="routed":
        if decode(packet).get("version")!=SPATIAL_QUERY:status="joint_trajectory_unsupported"
        else:
            t=travel(memory,program,packet,path)
            require(t.facts==nav.joint.facts,"inconsistent factual lanes")
            status=t.status;trajectory=t.wire()
    require(atlas_pin==catalog.digest() and nav.atlas_digest==atlas_pin and m_pin==memory.generation
            and theta_pin==program.digest and observed_epoch==memory.owner._atlas.epoch
            and calibration_epoch==program.calibration._atlas.epoch,"generation changed during read")
    return UnifiedFrame(sha256(packet).hexdigest(),atlas_pin,m_pin,theta_pin,status,nav.wire(),trajectory)

def current(memory,program,packet,catalog,view64,path,prior,*,proposal=None):
    return (type(prior)is UnifiedFrame and memory.current() and program.current()
            and memory.content_current() and prior==read(memory,program,packet,catalog,view64,path,proposal=proposal))

@dataclass(frozen=True)
class Interval:
    status:str
    value:tuple|None=None

def interval(memory,program,packet,catalog,view64,path,frame,parameter,unit,dtype):
    """Factual-view consumer. Never interpret absent, conflict, or stale as zero.

    The interval is an external witness result, not a tangent prediction or
    physical decoder feature. Revalidate exact unified frame before use.
    """
    if not current(memory,program,packet,catalog,view64,path,frame):return Interval("stale")
    evidence=decode(frame.navigation)["read"]["facts"]["evidence"]
    if evidence["status"]!="observed":return Interval(evidence["status"])
    cells=[c for c in evidence["intervals"] if c[0]==parameter]
    if not cells:return Interval("absent")
    if len(cells)!=1:return Interval("ambiguous")
    _,status,u,d,value,_=cells[0]
    if (u,d)!=(unit,dtype):return Interval("wrong_type")
    if status!="observed":return Interval(status)
    if (not isinstance(value,list) or len(value)!=2 or
        any(type(x) not in (int,float) or not math.isfinite(x) for x in value) or value[0]>value[1]):
        return Interval("invalid")
    return Interval("observed",tuple(value))
