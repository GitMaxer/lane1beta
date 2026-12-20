"""Matched two-name lessons and held-out transfer questions."""

if __package__:
    from .voice_selective_data import relation
else:
    from voice_selective_data import relation

NAMES = ("Alice", "Bob", "Carol", "David", "John", "Mary", "Tom", "Lisa",
         "Jack", "Rose", "Peter", "Jane")

# Eight distinct directed relations, exposed from both viewpoints. The
# evaluation edges below are disjoint from these teaching edges.
LESSON_EDGES = ((0, 10), (1, 10), (2, 10), (3, 10),
                (4, 11), (5, 11), (6, 11), (7, 11))
# Held-out pairs involving the two newly introduced names.
EVAL_EDGES = ((8, 10), (9, 11), (8, 11), (9, 10))
LESSON_OBJECTS = ("bag", "ball")
EVAL_OBJECTS = ("spoon", "bike", "pencil", "mug")


def lessons():
    for i, (a, b) in enumerate(LESSON_EDGES):
        for perspective in (0, 1):
            x, y = (a, b) if perspective == 0 else (b, a)
            # Balance give/loan independent of participant order and question order.
            loan = bool((i + perspective) % 2)
            pairs = relation(x, y, LESSON_OBJECTS[i % 2], loan,
                             inverse=bool((i // 2 + perspective) % 2),
                             when=("Today", "Yesterday")[i % 2], people=NAMES)
            yield f"partner_{i}_{perspective}", (NAMES[x], NAMES[y]), pairs


def evaluation():
    rows = []
    for i, (a, b) in enumerate(EVAL_EDGES):
        # Two actions, two questions each. Keep a fixed event direction for both.
        x,y=(a,b) if i%2==0 else (b,a)
        for perspective in (0, 1):
            loan = bool(perspective ^ (i % 2))
            pair = relation(x, y, EVAL_OBJECTS[i], loan,
                            inverse=bool(i//2),
                            when=("Yesterday", "Today")[i%2], people=NAMES)
            rows.extend(pair if perspective==0 else pair[::-1])
    yield "forward_0", rows
    yield "reverse_0", list(reversed(rows))
