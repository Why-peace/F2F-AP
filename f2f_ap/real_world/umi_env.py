from umi.real_world.bimanual_umi_env import BimanualUmiEnv
from f2f_ap.real_world.action_plan import ActionPlan


class F2FUmiEnv(BimanualUmiEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.plan = ActionPlan()

    def start_episode(self, start_time=None):
        self.plan = ActionPlan()
        return super().start_episode(start_time)

    def end_episode(self):
        self.plan = ActionPlan()
        return super().end_episode()

    def exec_actions(self, actions, timestamps, compensate_latency=False):
        accepted, times, now = super().exec_actions(actions, timestamps, compensate_latency)
        self.plan.update(accepted, times, now)

    def get_obs(self, future_steps=0):
        # Only proprioception is projected. Camera timestamps stay unchanged.
        return self.plan.project(super().get_obs(), future_steps, self.frequency,
                                 self.robot_down_sample_steps, self.gripper_down_sample_steps)
