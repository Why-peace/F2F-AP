import sys
import unittest
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party')]

from diffusion_policy.workspace.train_diffusion_unet_image_workspace import policy_param_groups
from f2f_ap.models.diffusion_unet_timm_policy import DiffusionUnetTimmPolicy
from f2f_ap.real_world.action_plan import ActionPlan
from f2f_ap.real_world.timing import configure_policy
from f2f_ap.trainers.dataloader.flow_dataloader import FlowDataset
from f2f_ap.trainers.train_policy import configure_training


def config(*overrides):
    with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / 'configs/policy')):
        cfg = hydra.compose(config_name='train_diffusion_unet_timm_umi_workspace',
                            overrides=list(overrides))
    configure_training(cfg)
    return cfg


class TestF2F(unittest.TestCase):
    def test_sampling(self):
        predictor = OmegaConf.load(ROOT / 'configs/predictor/flow_transformer.yaml')
        for aligned, offset, flow_offset in [(False, 4, 18), (True, 24, 24)]:
            cfg = config('task.align_horizon=true') if aligned else config()
            self.assertEqual(cfg.policy.policy_type, 'f2f')
            data = hydra.utils.instantiate(cfg.task.dataset)
            sample = data.sampler.sample_sequence(50)
            target = data.sampler.indices[50][0] + offset
            np.testing.assert_array_equal(sample['future_camera0_rgb'][-1],
                                          data.replay_buffer['camera0_rgb'][target])
            np.testing.assert_array_equal(sample['action'][0], data.sampler.replay_buffer['action'][target])
            if aligned:
                predictor.dataset_cfg.align_horizon = True
            flow = FlowDataset('data/mini_demo/predictor/lmdb', **predictor.dataset_cfg)
            self.assertEqual(flow.future_offset, flow_offset)

    def test_modes(self):
        for mode, horizon, steps in [('asyc', 2, 0), ('syc', 2, 0), ('vlash', 2, 4), ('f2f', 7, 4)]:
            cfg = config('policy.policy_type=' + mode)
            self.assertEqual(cfg.task.predictor_horizon, horizon)
            self.assertEqual('flow_predictor' in cfg.policy, mode == 'f2f')
            for stride in (2, 4):
                self.assertEqual(configure_policy(cfg, ROOT, 10, stride), steps)

    @torch.no_grad()
    def test_flow_windows(self):
        cfg = config()
        policy = DiffusionUnetTimmPolicy.__new__(DiffusionUnetTimmPolicy)
        torch.nn.Module.__init__(policy)
        policy.obs_horizon = cfg.policy.obs_horizon
        policy.predictor_input_len = cfg.policy.predictor_input_len
        policy.flow_predictor = hydra.utils.instantiate(cfg.policy.flow_predictor).eval()
        item = hydra.utils.instantiate(cfg.task.dataset)[40]
        obs = {k: v.unsqueeze(0) for k, v in item['obs'].items()}
        frames = obs['camera0_rgb'].clone()
        result = policy._flow_observations(obs)
        self.assertNotIn('future_camera0_rgb', result)
        self.assertEqual(result['camera0_rgb'].size(1), 2)
        for i in (0, 1):
            expected = policy.flow_predictor.reconstruct(frames[:, i:i + 6])
            torch.testing.assert_close(result['camera0_rgb'][:, i], expected)
        torch.testing.assert_close(obs['camera0_rgb'], frames)

    def test_optimizer(self):
        model = torch.nn.Module()
        model.obs_encoder = torch.nn.Linear(2, 2)
        model.pred_projector = torch.nn.Linear(2, 2)
        model.gt_projector = torch.nn.Linear(2, 2)
        model.logit_scale = torch.nn.Parameter(torch.ones(()))
        model.flow_predictor = torch.nn.Linear(2, 2).requires_grad_(False)
        groups = policy_param_groups(model, 3e-5)
        self.assertCountEqual([id(p) for g in groups for p in g['params']],
                              [id(p) for p in model.parameters() if p.requires_grad])

    def test_plan(self):
        plan = ActionPlan()
        obs = dict(timestamp=np.array([0.9, 1.0]), camera0_rgb=np.zeros((7, 1)),
                   robot0_eef_pos=np.zeros((2, 3)), robot0_eef_rot_axis_angle=np.zeros((2, 3)),
                   robot0_gripper_width=np.zeros((2, 1)))
        self.assertIs(plan.project(obs, 0, 10), obs)
        np.testing.assert_array_equal(plan.project(obs, 4, 10)['robot0_eef_pos'], 0)
        actions = np.zeros((3, 7))
        actions[:, [0, 5, 6]] = np.array([0.2, 0.4, 0.6])[:, None]
        plan.update(actions, np.array([1.2, 1.4, 1.6]), 1.1)
        result = plan.project(obs, 4, 10)
        for key, column in [('robot0_eef_pos', 0), ('robot0_eef_rot_axis_angle', 2),
                            ('robot0_gripper_width', 0)]:
            np.testing.assert_allclose(result[key][:, column], [0.3, 0.4])
        self.assertIs(result['camera0_rgb'], obs['camera0_rgb'])
        self.assertIs(result['timestamp'], obs['timestamp'])
        plan.update(actions[:1], np.array([1.4]), 1.15)
        np.testing.assert_allclose(plan.project(obs, 4, 10)['robot0_eef_pos'][:, 0], 0.2)


if __name__ == '__main__':
    unittest.main()
