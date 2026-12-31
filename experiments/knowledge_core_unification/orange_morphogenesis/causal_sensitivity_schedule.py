"""M331 bounded source-independent causal physiological pulse scheduler.
A pulse uses only the preceding native comparator margin/availability,
never a future state or content class. Fixed quota and horizon; gain2 on
four of16 ticks yields the same nominal squared gain as gain1 constant.
Explicitly account for actual realized afferent dose separately.
"""
import numpy as np

def sensitivity(margin,refr,down,*,window=.25):
    m=np.asarray(margin);r=np.asarray(refr);d=np.asarray(down)
    if m.shape!=r.shape or m.shape!=d.shape or not len(m) or not np.isfinite(m).all() or not np.isfinite(r).all() or not .01<=window<=2.:raise ValueError('bounded measured physiology')
    return float(np.mean((abs(m)<=window)&(r<=0)&~d.astype(bool)))

class CausalPulseSchedule:
    def __init__(self,horizon,quota,threshold):
        if type(horizon)is not int or type(quota)is not int or not 1<=quota<=horizon<=256 or not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('bounded pulse policy')
        self.horizon=horizon;self.quota=quota;self.threshold=float(threshold);self.t=0;self.used=0
    def tick(self,score):
        if self.t>=self.horizon or not np.isfinite(score) or not 0<=score<=1:raise ValueError('invalid current score')
        remaining=self.quota-self.used;left=self.horizon-self.t;choose=remaining>0 and (remaining==left or score>=self.threshold)
        self.t+=1;self.used+=int(choose);return bool(choose)
