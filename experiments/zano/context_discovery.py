import math

class Router:
    def __init__(self, capacity, radius=.4, rate=.05):
        if type(capacity) is not int or capacity<1 or not 0<radius<2 or not 0<rate<=1:
            raise ValueError('configuration')
        self.capacity=capacity; self.radius=radius; self.rate=rate
        self.centers=[]; self.weights=[]
    def route(self, activity, learn=False):
        x=tuple(map(float,activity))
        norm=math.hypot(*x)
        if not x or not math.isfinite(norm) or norm==0: raise ValueError('activity')
        x=tuple(v/norm for v in x)
        if self.centers and len(x)!=len(self.centers[0]): raise ValueError('dimension')
        distances=[math.dist(x,c) for c in self.centers]
        if distances and min(distances)<=self.radius:
            i=min(range(len(distances)),key=distances.__getitem__)
            if learn:
                c=tuple((1-self.rate)*a+self.rate*b for a,b in zip(self.centers[i],x))
                n=math.hypot(*c)
                self.centers[i]=tuple(v/n for v in c)
            return i
        if not learn or len(self.centers)>=self.capacity: return None
        self.centers.append(x); self.weights.append(0.)
        return len(self.centers)-1
    def train(self, activity, target, lr=.1):
        if not math.isfinite(target) or not 0<lr<=1: raise ValueError('learning')
        i=self.route(activity,True)
        if i is not None: self.weights[i]+=lr*(target-self.weights[i])
        return i
    def predict(self,activity):
        i=self.route(activity)
        return None if i is None else self.weights[i]
