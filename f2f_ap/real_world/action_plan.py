import numpy as np

from umi.common.interpolation_util import PoseInterpolator, get_interp1d


class ActionPlan:
    def __init__(self):
        self.timestamps = np.empty(0)
        self.actions = None

    def update(self, actions, timestamps, now):
        if not len(timestamps):
            return
        keep = (self.timestamps > now) & (self.timestamps < timestamps[0])
        if keep.any():
            actions = np.concatenate((self.actions[keep], actions))
            timestamps = np.concatenate((self.timestamps[keep], timestamps))
        self.timestamps = np.array(timestamps, copy=True)
        self.actions = np.array(actions, copy=True)

    def project(self, obs, steps, frequency, robot_stride=1, gripper_stride=1):
        if steps == 0:
            return obs
        if steps < 0 or frequency <= 0:
            raise ValueError("Invalid projection timing")
        t = obs['timestamp'][-1]
        keep = self.timestamps > t
        result = dict(obs)

        def sample(values, planned, stride, is_pose=False):
            dt = stride / frequency
            times = t - np.arange(len(values))[::-1] * dt
            query = times + steps / frequency
            if keep.any():
                times = np.concatenate((times, self.timestamps[keep]))
                values = np.concatenate((values, self.actions[keep, planned]))
            if len(times) == 1:
                return values.copy()
            interpolate = PoseInterpolator if is_pose else get_interp1d
            return interpolate(times, values)(query)

        i = 0
        while f'robot{i}_eef_pos' in obs:
            pos = f'robot{i}_eef_pos'
            rot = f'robot{i}_eef_rot_axis_angle'
            width = f'robot{i}_gripper_width'
            pose = np.concatenate((obs[pos], obs[rot]), axis=-1)
            j = i * 7
            projected = sample(pose, slice(j, j + 6), robot_stride, is_pose=True)
            result[pos], result[rot] = projected[:, :3], projected[:, 3:]
            result[width] = sample(obs[width], slice(j + 6, j + 7), gripper_stride)
            i += 1
        return result
