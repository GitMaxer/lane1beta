"""One hidden link, one possible measurement, one independent diagnosis."""
from dataclasses import asdict
import json
from hkb import SemanticModel, continue_path, recommend, Inquiry
from .worlds import synthetic
from .diagnosis import chess, instruments


def run():
    task = synthetic(10000, 2401)
    view = task.view
    model = SemanticModel(view.extract(task.world, task.train, training=True))
    calibration = model.calibrate(view.extract(task.world, task.cal), task.cal_labels)
    sample = task.test[:3]
    question = sample[0]
    hidden = (0, 3, 5)
    masked = view.extract(task.world, [question], hide=[hidden])
    request, = recommend(model, masked, [hidden])
    before, = model.propose(masked, calibration)
    # Reveal only the chosen measurement. The test label is still unavailable.
    still_hidden = tuple(k for k in hidden if view.inputs[k] != request.path)
    measured = view.extract(task.world, [question], hide=[still_hidden])
    after, = model.propose(measured, calibration)
    complete = model.propose(view.extract(task.world, sample), calibration)
    downstream = continue_path(task.world, after, ("zone",))
    d = chess()
    planner = Inquiry(d, instruments(d), budget=4)
    first = planner.next().question
    return {
        "empty_observed_link": not task.world.lookup(question.scope, question.subject, "link"),
        "before": asdict(before), "request": asdict(request),
        "after": asdict(after), "possible_zones": downstream,
        "full_input_examples": [
            {"status": p.status, "choices": p.choices, "zones": continue_path(task.world, p, ("zone",)),
             "hidden_answer_for_scoring_only": y}
            for p, y in zip(complete, task.test_labels)
        ],
        "chess_review": {
            "assumptions": d.alternatives, "ask": first.question,
            "if_yes": planner.next(((first.key, True),)).question.question,
            "if_no": planner.next(((first.key, False),)).question.question,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
