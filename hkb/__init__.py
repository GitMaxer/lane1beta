"""HKB-Ultimate. Typed observations, laws and revision-safe semantic readers."""
from .core import Fact, Law, Map, Role, Trace, inspect, read
from .review import Journal, diagnose
from .geometry import Chart, discover, qualified_read, alternatives, LocalFrame
from .semantic import Query, View, SemanticModel, Proposal, continue_path
from .acquisition import recommend
from .inquiry import Inquiry, GuardedInquiry, Probe
from .multiscale import LocalAtlas, ExceptionBank, ActiveSearch, PairGuard, UncertainSearch
from .bridges import Extension, Audit, ContextReader
from .topology import LawBook, Edition
from .partition import PartitionBook
from .value import Candidates, Research
