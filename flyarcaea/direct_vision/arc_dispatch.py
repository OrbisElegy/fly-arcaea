"""Arc decisions from frozen probabilities and XY on the capture media clock."""

COLORS=("cyan","magenta")
LEAD=145_000_000
LAG=87_100_000
TICK=2_000_000


class PointerSink:
    """Schedule one independently held pointer per colour on a 2 ms virtual sink."""
    def __init__(self,threshold):
        self.threshold=float(threshold)
        self.held={}
        self.seq=0
        self.last_source=None

    def _event(self,col,phase,source,target):
        x,y=self.held[col]
        row=dict(seq=self.seq,kind="arc",phase=phase,pointer_id=6+col,color=COLORS[col],
                 source_pts_ns=int(source),ready_ns=int(source+LAG),target_ns=int(target),
                 send_ns=int((target+TICK-1)//TICK*TICK),x=float(x),y=float(y))
        self.seq+=1
        return row

    def update(self,source,probability,xy):
        source=int(source)
        if self.last_source is not None and source<=self.last_source:
            raise ValueError("Non-increasing source PTS")
        self.last_source=source
        emitted=[]
        for col in range(2):
            if probability[col]>=self.threshold:
                phase="move" if col in self.held else "down"
                self.held[col]=xy[col]
                emitted.append(self._event(col,phase,source,source+LEAD))
            elif col in self.held:
                emitted.append(self._event(col,"up",source,source+LEAD))
                del self.held[col]
        return emitted

    def close(self,end_ns):
        rows=[self._event(col,"up",self.last_source,int(end_ns)+TICK) for col in self.held]
        self.held.clear()
        return rows


def events(pts,prob,xy,threshold,end):
    sink=PointerSink(threshold)
    for t,p,q in zip(pts,prob,xy,strict=True):
        if int(t)+LEAD>end:
            break
        yield from sink.update(t,p,q)
    yield from sink.close(end)
