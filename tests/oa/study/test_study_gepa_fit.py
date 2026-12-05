"""Evidence tests for the GEPA fit question.

These do not build a Study module. They pin the two integration facts the
feasibility memo relies on: a registered custom engine can run through
``optimize_anything`` and the Study can read paired held-out test scores from
the result, while the engine itself cannot see the test split through the eval
server. They also pin that the GEPA seed comes from ``engine_config`` because
the cross-engine config and Task have no seed field.
"""

from __future__ import annotations

import tempfile

from gepa.oa.config import OptimizeAnythingConfig
from gepa.oa.engine import Result
from gepa.oa.engines.gepa import GepaEngine
from gepa.oa.registry import register_engine
from gepa.optimize_anything import optimize_anything


def test_registered_engine_runs_and_result_exposes_paired_test_scores() -> None:
    seen: dict[str, object] = {}

    class EchoEngine:
        name = "test_study_feasibility_echo"

        def __init__(self, config: OptimizeAnythingConfig) -> None:
            self.config = config

        def run(self, task, server):
            seen["task_test_len"] = len(task.test_set or [])
            seen["server_test_split"] = list(server.iter_split("test"))
            seen["server_train"] = len(list(server.iter_split("train")))
            seen["server_val"] = len(list(server.iter_split("val")))
            return Result(best_candidate=task.seed_candidate, best_score=0.0)

        def process_result(self, result, output_dir) -> None:
            return

    register_engine("test_study_feasibility_echo", EchoEngine)

    def evaluator(candidate, example=None):
        score = float(example["score"]) if example is not None else 0.0
        return score, {"candidate": candidate}

    with tempfile.TemporaryDirectory() as tmp:
        result = optimize_anything(
            seed_candidate="seed",
            evaluator=evaluator,
            dataset=[{"id": "train", "score": 0.1}],
            valset=[{"id": "val", "score": 0.2}],
            test_set=[{"id": "t1", "score": 1.0}, {"id": "t2", "score": 3.0}],
            config=OptimizeAnythingConfig(
                engine="test_study_feasibility_echo",
                max_evals=10,
                output_dir=tmp,
            ),
        )

    assert seen == {
        "task_test_len": 2,
        "server_test_split": [],
        "server_train": 1,
        "server_val": 1,
    }
    assert result.metadata["baseline_test_scores"] == {"t1": 1.0, "t2": 3.0}
    assert result.metadata["test_scores"] == {"t1": 1.0, "t2": 3.0}
    assert result.metadata["budget"]["max_evals"] == 10
    assert result.metadata["engine"] == "test_study_feasibility_echo"


def test_gepa_seed_comes_from_engine_config_not_the_cross_engine_config() -> None:
    config = OptimizeAnythingConfig(engine="gepa", max_evals=10, engine_config={"engine": {"seed": 7}})
    engine = GepaEngine(config)

    assert engine.gepa_config.engine.seed == 7
    assert not hasattr(config, "seed")
