"""Write a Gauntlet study about a DSPy program in a few lines.

The program and metric stay fixed. Each arm is a DSPy optimizer, or the
uncompiled program as a baseline. The study scores every item itself, and every
call runs with the LM and adapter configured when the study was built. The core
ladder, claim, check, ledger, and verdict are unchanged.

Example::

    import dspy
    from gepa.adapters.dspy_study import Split, Splits, Study, run_study

    study = Study(
        name="sentiment-fewshot",
        hypothesis="BootstrapFewShot beats the uncompiled program.",
        program=dspy.Predict("sentence -> sentiment"),
        metric=lambda gold, pred: gold.sentiment == pred.sentiment,
        train=train,
        splits=Splits(dev=Split("dev", dev), held_out=Split("held-out", test)),
        treatment=dspy.BootstrapFewShot(),
    )
    print(run_study(study, "runs/sentiment-fewshot").summary)
"""

from gepa.adapters.dspy_study.arms import Arm, Metric, adapt_metric
from gepa.adapters.dspy_study.study import Study, register_study, run_study
from gepa.oa.study import Claim, Ladder, Rung, Split, Splits, StudyCheck, StudyResult, Verdict

__all__ = [
    "Arm",
    "Claim",
    "Ladder",
    "Metric",
    "Rung",
    "Split",
    "Splits",
    "Study",
    "StudyCheck",
    "StudyResult",
    "Verdict",
    "adapt_metric",
    "register_study",
    "run_study",
]
