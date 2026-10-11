"""Runs a fixed action sequence against a local environment and records a Trajectory."""
from environments.local.env import LocalEnvironment
from trajectories.schema import Action, Step, Trajectory


def run_trajectory(env: LocalEnvironment, task_config: dict, actions: list[Action]) -> Trajectory:
    tracked = task_config["tracked_files"]
    env.reset(task_config)
    initial_state = env.snapshot(tracked)

    steps = []
    for action in actions:
        state_before = env.snapshot(tracked)
        env.execute(action)
        state_after = env.snapshot(tracked)
        steps.append(Step(action=action, state_before=state_before, state_after=state_after))

    final_state = env.snapshot(tracked)
    return Trajectory(
        task_id=task_config["id"],
        instruction=task_config["instruction"],
        source="local",
        initial_state=initial_state,
        steps=steps,
        final_state=final_state,
    )
