"""Next vocabulary step for supervised detail-suffix examples."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from voice_detail_data import OBJECTS as OLD_OBJECTS, TIMES, _detail_answer
from voice_partner_length import STUDY, views
from voice_partner_vocab import NAMES
from voice_focus_bench import EVENTS

NEW_OBJECTS = ("ring", "box", "card", "key")
OBJECTS = OLD_OBJECTS + NEW_OBJECTS
EDGES = STUDY + ((0, 8), (1, 9))


def queries(sender, receiver, thing, when, inverse):
    for (prompt, _), focus in zip(views(sender, receiver, thing, when, inverse),
                                  ("sent", "received"), strict=True):
        question = prompt.removesuffix(f"the {thing}?") + "the item? Give details."
        yield question, _detail_answer(sender, receiver, thing, when, focus)


def lessons():
    """Yield 40 rows (prompt, answer): two directions per edge, four new items."""
    # One new object per direction gives 40 questions: two role queries each.
    for edge_i, (left, right) in enumerate(EDGES):
        for direction in (0, 1):
            si, ri = (left, right) if direction == 0 else (right, left)
            sender, receiver = NAMES[si], NAMES[ri]
            block, offset = divmod(edge_i * 2 + direction, len(NEW_OBJECTS))
            item = (offset + block) % len(NEW_OBJECTS)
            thing = NEW_OBJECTS[item]
            when = TIMES[(item + block) % 2]
            inverse = bool((block // 2 + item // 2) % 2)
            yield from queries(sender, receiver, thing, when, inverse)


def evaluation():
    """Yield forward/reverse 16-pair probes from held-out EVENT scenes."""
    rows = []
    for i, (sender, receiver, _obj, when, inverse) in enumerate(EVENTS):
        for thing in (NEW_OBJECTS[i], OLD_OBJECTS[i]):
            rows.extend(queries(sender, receiver, thing, when, inverse))
    yield "forward_0", rows
    yield "reverse_0", rows[::-1]
