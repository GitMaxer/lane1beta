"""A direct edge, an indirect consequence, and a late change on fresh controls."""
from hkb import LivingBook, LiveMonitor, Sample, Source, discover_system, setting
from hkb.experimental import locations
from hkb.temporal import rms
from .worlds import Lab
from .chronology import menus


def example():
    lab = Lab(17300)
    job = discover_system(*lab.opening(), lab.menu, lab.measure)
    ruling = job.theory.audit(*lab.audits())
    book = LivingBook()
    key = book.register(ruling)
    monitor = LiveMonitor(book, key, locations(lab.future), distinguish=True)

    def read(b, j, point):
        action = {"reverse": 2} if b >= 2 else {}
        y = lab.goal((setting(*point),), **action)
        return Sample.read(Source(f"independent.{b}.{j}"), [point], y, mode=lab.setup.mode)

    for i, menu in enumerate(menus(lab.seed)):
        monitor.advance(i, 8, menu, read, adaptive=True)
    frozen = ruling.model.predict(lab.future)[1]
    recent = [v for item in monitor.history for v in item.prediction]
    hidden = [*lab.goal(lab.future[:16]), *lab.goal(lab.future[16:], reverse=2)]
    return job, monitor, frozen, recent, hidden


if __name__ == "__main__":
    job, monitor, frozen, recent, hidden = example()
    print("Dimension", job.rank, "variables", job.graph.names)
    print("Direct edges", job.graph.edges)
    print("Total effects", job.graph.total)
    for d in monitor.history:
        print(d.block, d.selected, "controls", len(d.controls))
    print("RMS frozen", rms(frozen-hidden))
    print("RMS live", rms([x-y for x, y in zip(recent, hidden)]))
