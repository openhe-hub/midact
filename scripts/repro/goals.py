"""LIBERO's own success predicates of every task of the suite, checked on the running scene.

The ten libero_goal tasks share one set of objects, so the goal of any of them can be asked of a
scene that was started for another.  Keys are the BDDL file names.
"""
import importlib
from pathlib import Path


class GoalBook:
    def __init__(self, scene) -> None:
        env_cls = type(scene.rs)
        parse = importlib.import_module(env_cls.__module__.split(".envs")[0] + ".envs.bddl_utils").robosuite_parse_problem
        self.rs = scene.rs
        self.goals, self.skipped = {}, {}
        for path in sorted(Path(scene.bddl).parent.glob("*.bddl")):
            goal = parse(str(path))["goal_state"]
            try:
                for state in goal:
                    self.rs._eval_predicate(state)
            except Exception as exc:  # noqa: BLE001 - names an object this scene does not have
                self.skipped[path.stem] = repr(exc)
                continue
            self.goals[path.stem] = goal

    def evaluate(self) -> dict:
        return {k: bool(all(self.rs._eval_predicate(s) for s in g)) for k, g in self.goals.items()}
