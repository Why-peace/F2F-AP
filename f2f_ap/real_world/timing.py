from pathlib import Path


def configure_policy(cfg, root, frequency, steps_per_inference):
    if frequency <= 0 or steps_per_inference < 1:
        raise ValueError("Control rate and inference stride must be positive")
    mode = cfg.policy.policy_type
    if mode == 'f2f':
        predictor = cfg.policy.flow_predictor
        for key, path in [('mask_path', 'data/finger_mask/mirror_gripper_mask.pt'),
                          ('load_path', 'outputs/flow_predictor/model_best.ckpt')]:
            if not Path(predictor.get(key) or '').is_file() and (Path(root) / path).is_file():
                predictor[key] = str(Path(root) / path)
    steps = cfg.task.latency_steps if mode in ('f2f', 'vlash') else 0
    print(f"{mode}: control {frequency:g} Hz, target inference "
          f"{frequency / steps_per_inference:g} Hz, lookahead {steps / frequency:.3f} s")
    return steps
