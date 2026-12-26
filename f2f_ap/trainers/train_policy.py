import pathlib
import sys

project_root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'third_party'))

import hydra
from omegaconf import OmegaConf
from diffusion_policy.workspace.base_workspace import BaseWorkspace

OmegaConf.register_new_resolver('eval', eval, replace=True)


def configure_training(cfg):
    if cfg.policy.policy_type not in ('f2f', 'vlash', 'asyc', 'syc'):
        raise ValueError(f"Unknown policy type: {cfg.policy.policy_type}")
    if cfg.policy.policy_type != 'f2f':
        cfg.task.predictor_horizon = cfg.task.img_obs_horizon
        del cfg.task.shape_meta.obs.camera0_rgb.future_horizon
        del cfg.policy.flow_predictor
    if cfg.policy.policy_type not in ['vlash', 'f2f']:
        cfg.task.latency_steps = 0
    if cfg.task.get('align_horizon', False):
        cfg.task.latency_frames = cfg.task.latency_steps * cfg.task.obs_down_sample_steps
    OmegaConf.resolve(cfg)


@hydra.main(version_base=None, config_path=str(project_root / 'configs' / 'policy'), config_name='train_diffusion_unet_timm_umi_workspace')
def main(cfg: OmegaConf):
    configure_training(cfg)
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()


if __name__ == '__main__':
    main()
