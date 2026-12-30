"""Explicit dispatch and candidate-specific matched sham in a fresh process.

Does not edit frozen adapters. A candidate-specific sham rotates the actual
fixed or dense_matched tangent, not the adaptive-bridge tangent. This is a
source-dependent orthogonal contrast with exact actual norm/angle, not
source-independent white noise. No native row/target/score override.
"""
import contextlib
import native_adapter as pre
import post_cleanup_adapter as post
MODE_CANDIDATES={'fixed_sham':'fixed','dense_matched_sham':'dense_matched'}
MODES=tuple(dict.fromkeys((*pre.MODES,*post.MODES,*MODE_CANDIDATES)))
make_atlas=pre.make_atlas
class SpecificShamScope:
    def __init__(self,core,atlas,mode,sources,emit,training=False):
        self.mode=mode;self.variant=MODE_CANDIDATES[mode]
        def log(r):
            q=dict(r,mode=self.mode)
            if q.get('geometry')is not None:q['geometry']=dict(q['geometry'],mode=self.mode,source_candidate=self.variant,matched_control='orthogonal_tangent_rotation')
            emit(q)
        self.base=pre.NativeScope(core,atlas,'sham',sources,log,training=training)
    @contextlib.contextmanager
    def scope(self):
        direction=pre.direction
        def candidate_direction(atlas,source,mode):
            pre.require(mode=='sham','unexpected candidate-specific sham scope geometry')
            return direction(atlas,source,self.variant)
        with pre._hook(pre,'direction',candidate_direction):
            with self.base.scope()as s:yield s

def NativeScope(core,atlas,mode,sources,emit,training=False):
    if mode in MODE_CANDIDATES:return SpecificShamScope(core,atlas,mode,sources,emit,training)
    if mode.startswith('post_'):return post.NativeScope(core,atlas,mode,sources,emit,training=training)
    return pre.NativeScope(core,atlas,mode,sources,emit,training=training)
