"""Reference integer-ms event transport; no Flat integration."""
from dataclasses import dataclass
import heapq
import math

@dataclass(frozen=True)
class Link:
    post: int
    delay: int
    weight: float

class Transport:
    def __init__(self):
        self.now=0
        self._queue=[]
        self._serial=0

    def fork(self):
        """Independent proposal queue; events are immutable tuples."""
        result=Transport()
        result.now=self.now;result._queue=self._queue.copy();result._serial=self._serial
        return result

    def emit(self, link, amplitude):
        if type(link.post) is not int or link.post<0 or type(link.delay) is not int or link.delay<1 or not math.isfinite(link.weight) or not math.isfinite(amplitude):
            raise ValueError("invalid event")
        value=link.weight*amplitude
        if not math.isfinite(value):
            raise ValueError("event overflow")
        heapq.heappush(self._queue,(self.now+link.delay,self._serial,link.post,value))
        self._serial+=1

    def advance(self, tick):
        """Return chronological events including original delivery timestamps."""
        if type(tick) is not int or tick<self.now:
            raise ValueError("clock cannot reverse")
        events=[]
        while self._queue and self._queue[0][0]<=tick:
            t,_,post,value=heapq.heappop(self._queue)
            events.append((t,post,value))
        self.now=tick
        return events

    def next_tick(self):
        return self._queue[0][0] if self._queue else None

def adapt_delay(delay, observed_lag, minimum=1, maximum=32):
    """One-tick bounded correction toward a measured target lag."""
    if any(type(v) is not int for v in (delay,observed_lag,minimum,maximum)) or not 1<=minimum<=delay<=maximum or observed_lag<1:
        raise ValueError("invalid delay")
    return min(maximum,max(minimum,delay+(observed_lag>delay)-(observed_lag<delay)))
