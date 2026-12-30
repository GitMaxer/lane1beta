"""Private per-instance exact native projector call-site guard.
Inspired by shared Blue04 hardening, generalized to current dynamic credit.
"""
import asyncio,contextlib,hashlib,inspect,math,os,sys,threading,torch
import ziwago.cortex.spiking_language as sl
from position_writer_guard import PositionScope,require
NATIVE=sl._update_projector
PIN="c808faff504e2fde6a7dbb30c2d0214d456245e8c389410fd3c94b8822745a1f"
def identity():
    try:task=asyncio.current_task()
    except RuntimeError:task=None
    return os.getpid(),threading.get_ident(),task
class BoundScope(PositionScope):
    def __init__(self,loop,credit):
        super().__init__(loop,"stock_observe")
        require(credit.loop is loop and callable(credit.call),"exact dynamic owner")
        self.credit=credit;self.execution=None;self.ns=None;self.binding=None;self.ticket=None;self.spent=False;self.called=False;self.applied=None;self.record_start=0
    def _active(self):
        require(self.execution==identity() and self.active and vars(self.loop).get("_learn_token") is self.bound and self.ns is self.bound.__func__.__globals__ and self.ns.get("_update_projector")is self.binding,"foreign/expired exact native binding")
    def _controls(self):
        rate=self.loop.learning_rate
        require(getattr(self.loop,"projector_optimizer",None)=="sgd"and getattr(self.loop,"projector_weight_decay",None)==0. and type(rate)in(float,int)and math.isfinite(rate)and 0<rate<=.25,"unsupported actual native controls")
    def _validate_binding(self):
        require(self.ns.get("_update_projector")is NATIVE and sl._update_projector is NATIVE,"exact private original projector")
    def _uninstall(self):
        if self.ns is not None and self.ns.get("_update_projector")is self.binding:self.ns["_update_projector"]=NATIVE
        if self.active and vars(self.loop).get("_learn_token")is self.bound:super().__exit__(None,None,None)
        self.execution=self.ns=self.binding=self.ticket=self.applied=None;self.called=False
    def __enter__(self):
        require(not self.spent and hashlib.sha256(inspect.getsource(NATIVE).encode()).hexdigest()==PIN,"one-use pinned actual writer")
        self._controls();self.spent=True;self.execution=identity()
        try:
            super().__enter__()
            self.ns=self.bound.__func__.__globals__;self._validate_binding()
            self.binding=self.update;self.ns["_update_projector"]=self.binding;self._active()
        except BaseException:self._uninstall();raise
        return self
    def __exit__(self,etype,exc,tb):
        require(self.execution==identity(),"foreign native scope exit")
        try:
            self._active()
            if etype is None:require(self.current is None and self.ticket is None and not self.called,"unfinished teacher")
        finally:self._uninstall()
        return False
    @contextlib.contextmanager
    def teacher(self,out,target,position,lesson_id,mod):
        self._active();self._controls()
        require(type(mod)in(float,int)and math.isfinite(mod)and mod>0 and self.loop.learning_rate*min(2.5,mod)<=.25 and self.ticket is None,"actual teacher gain/ticket")
        with super().teacher(out,target,position,lesson_id,mod):
            W=self.loop.w_projector;self.ticket=(self.current,W,W._version)
            self.called=False;self.applied=None;self.record_start=len(self.credit.records)
            try:yield self
            finally:self.ticket=None;self.called=False;self.applied=None
    def update(self,W,x,e,gain,**kw):
        self._active();c=self.current;t=self.ticket
        require(t is not None and c is t[0] and not c["result"] and c["writer"] and self.record is not None and "actual_applied_norm"in self.record and not self.called,"unbound or repeated actual teacher/encoder writer")
        f=sys._getframe(1);l=f.f_locals
        require(f.f_code is self.bound.__func__.__code__ and f.f_globals is self.ns and l.get("self")is self.loop and l.get("cortical_out")is c["out"] and l.get("target_token")==c["target"]and l.get("read")is x and l.get("device_error")is e and l.get("mod")==c["mod"],"not exact cloned native writer call site")
        require(W is t[1] and W is self.loop.w_projector and W._version==t[2] and W.dtype==torch.float32 and W.device.type=="cpu"and x.ndim==e.ndim==1 and W.shape==(len(x),len(e)) and e.dtype==torch.float32 and bool(torch.isfinite(e).all()),"malformed or changed native projector")
        self._controls()
        require(kw.get("optimizer")=="sgd"and kw.get("weight_decay")==0. and type(gain)in(float,int)and math.isfinite(gain)and 0<gain<=.25 and gain==self.loop.learning_rate*c["mod"],"exact actual gain/optimizer")
        self.called=True
        ret=self.credit.call(W,x,e,gain,**kw)
        self.applied=float(ret[1]);require(math.isfinite(self.applied)and self.applied>=0.,"native applied norm")
        return ret
    def result(self,r):
        self._active();require(self.ticket is not None and self.current is self.ticket[0],"actual teacher result owner")
        super().result(r);z=self.rows[-1]
        if z["scored"]:
            require(self.called and self.applied is not None and abs(z["w_applied"]-self.applied)<=1e-6 and len(self.credit.records)==self.record_start+1,"actual one native projector receipt")
        else:require(not self.called and len(self.credit.records)==self.record_start,"eventless projector refusal")
