"""RoboDojo side: Fast-RUA's own episode loop, wrapped by the recorder and cue clock (sim_side.py)."""
import os

from XPolicyLab.policy.RuaDuplex import sim_side
from XPolicyLab.policy.RuaHarness import deploy as base


def eval_one_episode(TASK_ENV, model_client):
    if os.environ.get("PD_REPLAY"):
        from XPolicyLab.policy.RuaDuplex import replay

        return replay.run(TASK_ENV)
    base.eval_one_episode(TASK_ENV, sim_side.attach(TASK_ENV, model_client))


def eval_one_episode_batch(TASK_ENV, model_client):
    eval_one_episode(TASK_ENV, model_client)
