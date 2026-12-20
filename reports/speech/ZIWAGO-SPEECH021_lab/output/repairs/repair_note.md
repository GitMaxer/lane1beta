# Local harness repair

SPEECH-021 diagnose seed 20263500 consumed its one-shot slot and stopped after baseline train:0. The exception came from `Flat.evaluation_context()` on exit: the context had registered its temporary `learn` overrides, while `runtime021.Route.run()` deleted `SLL.learn` and `Mesh.learn` before the context restored them. That caused a duplicate `delattr`.

The runner now leaves those fail-closed wrappers under the owning evaluation transaction. Added a mock regression that models transaction-owned cleanup and preserves the no-learner-call guarantee. Seven targeted tests pass. Seed 20263500 was not retried. No protocol, physiology, production source, weights, or checkpoint changed.
