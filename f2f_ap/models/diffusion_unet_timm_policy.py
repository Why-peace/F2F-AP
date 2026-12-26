from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.vision.timm_obs_encoder import TimmObsEncoder
from diffusion_policy.common.pytorch_util import dict_apply
from f2f_ap.models.dynamic_predictor import FlowTransformer


class DiffusionUnetTimmPolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            obs_encoder: TimmObsEncoder,
            flow_predictor: FlowTransformer =None, 
            frozen_flow_predictor=True,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            input_pertub=0.1,
            inpaint_fixed_action_prefix=False,
            train_diffusion_n_samples=1,
            obs_horizon = 2,
            predictor_input_len = 6,
            contrastive_loss_weight = 1.0,
            projection_dim = 512,
            ignore_time_diff_threshold = 10,
            policy_type = 'f2f',
            # parameters passed to step
            **kwargs
        ):
        super().__init__()

        # parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        action_horizon = shape_meta['action']['horizon']
        # get feature dim
        obs_feature_dim = np.prod(obs_encoder.output_shape())

        # create diffusion model
        assert obs_as_global_cond
        input_dim = action_dim
        global_cond_dim = obs_feature_dim

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )
        self.clip_or_not = contrastive_loss_weight != 0

        self.obs_encoder = obs_encoder
        self.flow_predictor = flow_predictor
        self.frozen_flow_predictor = frozen_flow_predictor
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon # used for training
        self.obs_as_global_cond = obs_as_global_cond
        self.input_pertub = input_pertub
        self.inpaint_fixed_action_prefix = inpaint_fixed_action_prefix
        self.train_diffusion_n_samples = int(train_diffusion_n_samples)
        self.obs_horizon = obs_horizon
        self.predictor_input_len = predictor_input_len
        self.contrastive_loss_weight = contrastive_loss_weight
        self.ignore_time_diff_threshold = ignore_time_diff_threshold
        if policy_type == 'f2f':
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
            self.pred_projector = nn.Sequential(
                nn.Linear(obs_feature_dim, projection_dim),
                nn.GELU(),
                nn.Linear(projection_dim, projection_dim)
            )
            self.gt_projector = nn.Sequential(
                nn.Linear(obs_feature_dim, projection_dim),
                nn.GELU(),
                nn.Linear(projection_dim, projection_dim)
            )
            if not self.clip_or_not:
                self.pred_projector.requires_grad_(False)
                self.gt_projector.requires_grad_(False)
                self.logit_scale.requires_grad_(False)
        self.policy_type = policy_type
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        if frozen_flow_predictor and self.flow_predictor is not None:
            self.flow_predictor.eval()
            for param in self.flow_predictor.parameters():
                param.requires_grad = False

        self.rtc_past_action = None
        self.rtc_past_poses = None

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_flow_predictor and self.flow_predictor is not None:
            self.flow_predictor.eval()
        return self

    def _flow_observations(self, obs):
        # Keep the original window intact for sampling after the training step.
        frames = obs['camera0_rgb']
        required = self.obs_horizon + self.predictor_input_len - 1
        if frames.size(1) != required:
            raise ValueError(f"F2F requires {required} frames, got {frames.size(1)}")
        imgs = torch.stack([
            self.flow_predictor.reconstruct(frames[:, i:i + self.predictor_input_len])
            for i in range(self.obs_horizon)
        ], dim=1)
        result = dict(obs)
        result.pop('future_camera0_rgb', None)
        result['camera0_rgb'] = imgs
        return result

    # ========= inference  ============
    def conditional_sample(self, 
            condition_data,
            condition_mask,
            local_cond=None,
            global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
        ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor], fixed_action_prefix: torch.Tensor=None) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        fixed_action_prefix: unnormalized action prefix
        result: must include "action" key
        """
        if self.policy_type == 'f2f':
            obs_dict = self._flow_observations(obs_dict)
            imgs = obs_dict['camera0_rgb']

            n = imgs.shape[0]
            k = np.random.randint(0, n)
            img_t = imgs[k][0].cpu().numpy()
            img_t = (img_t * 255).astype(np.uint8)
            img_t = img_t.transpose(1,2,0)

        assert 'past_action' not in obs_dict # not implemented yet

        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        B = next(iter(nobs.values())).shape[0]

        # condition through global feature
        global_cond = self.obs_encoder(nobs)

        # empty data for action
        cond_data = torch.zeros(size=(B, self.action_horizon, self.action_dim), device=self.device, dtype=self.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        if fixed_action_prefix is not None and self.inpaint_fixed_action_prefix:
            n_fixed_steps = fixed_action_prefix.shape[1]
            cond_data[:, :n_fixed_steps] = fixed_action_prefix
            cond_mask[:, :n_fixed_steps] = True
            cond_data = self.normalizer['action'].normalize(cond_data)

        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data, 
            condition_mask=cond_mask,
            local_cond=None,
            global_cond=global_cond,
            **self.kwargs)
        
        # unnormalize prediction
        assert nsample.shape == (B, self.action_horizon, self.action_dim)
        action_pred = self.normalizer['action'].unnormalize(nsample)
        
        if self.policy_type == 'f2f':
            result = {
                'action': action_pred,
                'action_pred': action_pred,
                'img': img_t
            }
        else:
            result = {
                'action': action_pred,
                'action_pred': action_pred
            }
        return result

    # ========= RTC inference ============
    def predict_action_rtc(
        self, obs_dict: Dict[str, torch.Tensor], 
        current_poses: np.ndarray, 
        steps_executed: int, 
        s: int = 5, 
        action_pose_repr: str = 'relative', 
        rtc_guidance_weight: float = 10.0) -> Dict[str, torch.Tensor]:
        import numpy as np
        from umi.common.pose_util import mat_to_pose10d, pose10d_to_mat
        
        B = next(iter(obs_dict.values())).shape[0]
        device = self.device
        A_prev = None
        W_mask = None
        
        if getattr(self, 'rtc_past_action', None) is not None and getattr(self, 'rtc_past_poses', None) is not None:
            H_past, D = self.rtc_past_action.shape[1], self.rtc_past_action.shape[2]
            d = H_past - steps_executed
            
            if d > 0:
                num_robots = D // 10
                # Pad transformed_action to full horizon H
                H = self.action_horizon
                transformed_action = np.zeros((B, H, D), dtype=np.float32)
                curr_p = current_poses[None, ...] if current_poses.ndim == 3 else current_poses
                
                for b in range(B):
                    if action_pose_repr == 'relative':
                        for r in range(num_robots):
                            T_prev, T_curr = self.rtc_past_poses[b, r], curr_p[b, r]
                            start_idx = r * 10
                            past_act_10d = self.rtc_past_action[b, steps_executed:, start_idx : start_idx + 9]
                            past_act_grip = self.rtc_past_action[b, steps_executed:, start_idx + 9 : start_idx + 10]
                            T_rel = np.linalg.inv(T_curr) @ T_prev
                            transformed_action[b, :d, start_idx : start_idx + 9] = mat_to_pose10d(T_rel @ pose10d_to_mat(past_act_10d))
                            transformed_action[b, :d, start_idx + 9 : start_idx + 10] = past_act_grip
                    else:
                        transformed_action[b, :d] = self.rtc_past_action[b, steps_executed:]
                
                A_prev = self.normalizer['action'].normalize(torch.from_numpy(transformed_action).to(device))
                
                W_mask = torch.zeros((B, H, D), device=device, dtype=self.dtype)
                for i in range(H):
                    if i < d: W_mask[:, i, :] = 1.0
                    elif d <= i < H - s:
                        denom = H - s - d + 1
                        if denom > 0:
                            c_i = (H - s - i) / denom
                            W_mask[:, i, :] = c_i * (np.exp(c_i) - 1) / (np.e - 1)

        nobs = self.normalizer.normalize(obs_dict)
        global_cond = self.obs_encoder(nobs)
        
        trajectory = torch.randn((B, self.action_horizon, self.action_dim), dtype=self.dtype, device=device)
        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps)
        dt = 1.0 / self.num_inference_steps
        
        for t in scheduler.timesteps:
            if A_prev is not None and W_mask is not None:
                trajectory = trajectory.detach().requires_grad_(True)
                model_output = self.model(trajectory, t, local_cond=None, global_cond=global_cond)
                
                alpha_prod_t = scheduler.alphas_cumprod[t]
                beta_prod_t = 1 - alpha_prod_t
                if scheduler.config.prediction_type == 'epsilon':
                    f_A1 = (trajectory - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
                else:
                    f_A1 = model_output
                
                e = W_mask * (A_prev - f_A1)
                loss = 0.5 * (e ** 2).sum()
                g = torch.autograd.grad(loss, trajectory)[0]
                
                tau = max(1.0 - (t.item() / scheduler.config.num_train_timesteps), 1e-4)
                lambda_tau = min(rtc_guidance_weight, 1.0 / (tau * dt ** 2))

                if scheduler.config.prediction_type == 'epsilon':
                    model_output = model_output - (beta_prod_t ** 0.5) * lambda_tau * g
                else:
                    model_output = model_output - lambda_tau * g
                    
                trajectory = trajectory.detach()
            else:
                model_output = self.model(trajectory, t, local_cond=None, global_cond=global_cond)
                
            trajectory = scheduler.step(model_output, t, trajectory, **self.kwargs).prev_sample

        action_pred = self.normalizer['action'].unnormalize(trajectory)
        self.rtc_past_action = action_pred.detach().cpu().numpy()
        self.rtc_past_poses = current_poses[None, ...].copy() if current_poses.ndim == 3 else current_poses.copy()
        
        return {'action': action_pred, 'action_pred': action_pred}

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        # normalize input
        obs = batch['obs']
        future_rgb = obs.get('future_camera0_rgb')
        gt_obs_rgb = None
        if self.policy_type == 'f2f':
            if self.clip_or_not:
                if future_rgb is None:
                    raise ValueError('F2F contrastive training requires future_camera0_rgb')
                gt_obs_rgb = future_rgb[:, -self.obs_horizon:].detach()
            obs = self._flow_observations(obs)

        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(obs)
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        assert self.obs_as_global_cond
        global_cond = self.obs_encoder(nobs)

        # contrastive loss
        if gt_obs_rgb is not None and self.clip_or_not:
            gt_obs_dict = dict(obs)
            gt_obs_dict['camera0_rgb'] = gt_obs_rgb
            nobs_gt = self.normalizer.normalize(gt_obs_dict)
            with torch.no_grad():
                gt_cond = self.obs_encoder(nobs_gt)

            pred_emb = self.pred_projector(global_cond)
            gt_emb = self.gt_projector(gt_cond)
            pred_feat = F.normalize(pred_emb, dim=-1)
            gt_feat = F.normalize(gt_emb, dim=-1)
            
            logit_scale = self.logit_scale.exp().clamp(max=100.0)
            logits_per_pred = logit_scale * pred_feat @ gt_feat.t()
            logits_per_gt = logits_per_pred.t()
            
            if 'meta' in batch:
                episode_ids = batch['meta']['episode_start_idx']
                step_ids = batch['meta']['step_idx']

                if episode_ids.device != pred_feat.device:
                    episode_ids = episode_ids.to(pred_feat.device)
                    step_ids = step_ids.to(pred_feat.device)

                same_episode = episode_ids[:, None] == episode_ids[None, :]
                step_diff = torch.abs(step_ids[:, None] - step_ids[None, :])
                is_too_close = step_diff < self.ignore_time_diff_threshold   
                mask_ignore = same_episode & is_too_close
                mask_ignore.fill_diagonal_(False)
                
                # Apply mask: Set ignored logits to -inf so softmax ignores them
                logits_per_pred.masked_fill_(mask_ignore, -1e4)
                logits_per_gt.masked_fill_(mask_ignore, -1e4)

            batch_size = pred_feat.shape[0]
            labels = torch.arange(batch_size, device=pred_feat.device)
            
            clip_loss = (
                F.cross_entropy(logits_per_pred, labels) +
                F.cross_entropy(logits_per_gt, labels)
            ) / 2

        # train on multiple diffusion samples per obs
        if self.train_diffusion_n_samples != 1:
            # repeat obs features and actions multiple times along the batch dimension
            # each sample will later have a different noise sample, effecty training 
            # more diffusion steps per each obs encoder forward pass
            global_cond = torch.repeat_interleave(global_cond, 
                repeats=self.train_diffusion_n_samples, dim=0)
            nactions = torch.repeat_interleave(nactions, 
                repeats=self.train_diffusion_n_samples, dim=0)

        trajectory = nactions
        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        # input perturbation by adding additonal noise to alleviate exposure bias
        # reference: https://github.com/forever208/DDPM-IP
        noise_new = noise + self.input_pertub * torch.randn(trajectory.shape, device=trajectory.device)

        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (nactions.shape[0],), device=trajectory.device
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise_new, timesteps)
        
        # Predict the noise residual
        pred = self.model(
            noisy_trajectory,
            timesteps, 
            local_cond=None,
            global_cond=global_cond
        )

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()

        if gt_obs_rgb is not None:
            return loss + self.contrastive_loss_weight * clip_loss
        else:
            return loss

    def forward(self, batch):
        return self.compute_loss(batch)