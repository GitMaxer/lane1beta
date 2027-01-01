import numpy as np
from experiments.knowledge_core_unification.yellow.y479.carrier import planned_delta_receipt
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
def test_planned_numpy_delta_diagnostic_exact():
 d=np.array([0.,-0.,.125,.75],dtype='f4')
 r=planned_delta_receipt(d)
 v=unpack(r);assert v.dtype==d.dtype and v.shape==d.shape and v.tobytes()==d.tobytes()
 # Non-contiguous diagnostic views preserve their logical byte order.
 assert unpack(planned_delta_receipt(d[::2])).tobytes()==d[::2].tobytes()
