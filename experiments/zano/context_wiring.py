"""Capacity-matched toy routing experiment; context labels are supplied."""
def run(routed, lr=.1):
    weights=[0.,0.]
    def predict(c):
        return weights[c] if routed else sum(weights)/2
    for c,target in [(0,1.)]*200+[(1,-1.)]*20:
        error=target-predict(c)
        if routed:
            weights[c]+=lr*error
        else:
            for i in range(2): weights[i]+=lr*error
    return abs(1-predict(0)),abs(-1-predict(1))

if __name__=='__main__':
    for routed in (False,True): print(routed,run(routed))
