# F2F-AP: Flow-to-Future Asynchronous Policy for Real-time Dynamic Manipulation

F2F-AP predicts future object motion from visual flow and conditions an asynchronous policy on anticipated observations, improving real-time dynamic manipulation under perception and control latency.

<p align="center">
  <a href="https://f2f-ap.github.io/">
    <img src="https://img.shields.io/badge/Project%20Page-F2F--AP/Demo%20Video-blue?style=for-the-badge" alt="Project Page/Demo Video">
  </a>
</p>

<p align="center">
  <img src="docs/pipeline.png" alt="F2F-AP pipeline" width="900">
</p>

## Highlights

- Flow-to-future predictor for short-horizon dynamic object motion.
- Asynchronous manipulation policy built on UMI and Diffusion Policy components.
- Real-world UR5 evaluation entry points and robot configuration template.
- Lightweight demo assets, each under 50 MB, for training and evaluation sanity checks.

## Installation

F2F-AP is developed on top of the UMI codebase. We follow the UMI installation style and add the extra packages needed by F2F-AP, including `lightning`, `deepspeed`, and the flow-data processing utilities.

The recommended platform follows UMI: Ubuntu 22.04 with an NVIDIA GPU. Install system packages first:

```bash
sudo apt install libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf
```

Create the conda environment:

```bash
mamba env create -f conda_environment.yaml
conda activate f2f_ap
```

If you already have a working UMI environment, you can instead compare it against `conda_environment.yaml` and install the F2F-AP additions: `lightning`, `deepspeed`, `supervision`, `scikit-learn`, `imagecodecs`, `lmdb`, and the SAM2 package used by `segment_with_boxes.py`.

## Demo Data

The repository includes small runnable demo assets:

- `data/mini_demo/policy/dataset.zarr.zip`: 18.7 MB UMI-style policy dataset, cropped to 2 episodes.
- `data/mini_demo/predictor/lmdb`: 23.6 MB LMDB flow-predictor dataset with 64 samples.
- `data/mini_demo/predictor/images_gx010632`: 40 image frames from `GX010632`, frames `0060.jpg` to `0099.jpg`.
- `outputs/flow_predictor/model_best.ckpt`: 30.7 MB flow-predictor checkpoint used by predictor evaluation and policy training.

These files are intended for smoke tests, not for reproducing full paper-scale performance.

## Train And Test

Run the flow-predictor image-sequence demo:

```bash
python scripts/eval_predictor.py \
  --img_dir data/mini_demo/predictor/images_gx010632 \
  --load_path outputs/flow_predictor/model_best.ckpt \
  --output outputs/predictor_eval/gx010632_demo.mp4
```

Run a short flow-predictor training smoke test:

```bash
python scripts/train_predictor.py \
  --train-dataset data/mini_demo/predictor/lmdb \
  --val-dataset data/mini_demo/predictor/lmdb \
  --epochs 1 \
  --gpus 0 \
  batch_size=2 num_workers=0 dry=true
```

Run a short policy training smoke test:

```bash
python scripts/train_policy.py \
  --dataset-path data/mini_demo/policy/dataset.zarr.zip \
  --gpus 0 \
  --num-processes 1 \
  training.num_epochs=1 \
  training.max_train_steps=2 \
  training.max_val_steps=1 \
  dataloader.batch_size=2 \
  val_dataloader.batch_size=2 \
  dataloader.num_workers=0 \
  val_dataloader.num_workers=0 \
  dataloader.persistent_workers=false \
  val_dataloader.persistent_workers=false \
  logging.mode=offline
```

The default policy is `f2f`. Pass `policy.policy_type=asyc` for the asynchronous ablation. Two six-frame windows (1–6 and 2–7) produce flow overlays on frames 6 and 7. To check sampling and inference offline, run `python tests/test_f2f.py` from the repository root.

Training preserves the original offsets by default. The policy shifts by 4 replay frames and the predictor uses (4 − 1) × 6 = 18 source frames. For a four-action-step horizon at 60 Hz with stride 6, train the predictor with `dataset_cfg.align_horizon=true` and the policy with `task.align_horizon=true`. Both then shift by 24 frames. Set `policy.flow_predictor.load_path` to the matching predictor checkpoint.

For real-world evaluation, edit `configs/real_world/eval_robots_config.yaml` with your robot IPs and calibration, then run:

```bash
python scripts/eval_real_ur5_no_space_mouse.py \
  --robot_config configs/real_world/eval_robots_config.yaml \
  -i outputs/policy/YOUR_POLICY_CHECKPOINT.ckpt \
  -o outputs/real_world
```

Both UR5 entry points default to 10 Hz control and one inference every two steps (target 5 Hz). Set `--steps_per_inference` to change cadence independently of the checkpoint's lookahead. With four steps, F2F and VLASH schedule the first action 400 ms after the observation timestamp. The deployment adapter estimates future poses and gripper widths from submitted waypoints and holds the latest available state when the plan runs out. Verify calibration and timing before hardware trials. Use `--init_joints` only when initial joint motion is intended.

## Data Processing Utilities

Policy replay buffers should be generated with the official UMI processing pipeline:

https://github.com/real-stanford/universal_manipulation_interface

F2F-AP additionally provides flow-predictor preprocessing tools under `scripts/data_processing/`:

- `video2image.py`: extracts masked image frames from videos.
- `downsample_images.py`: downsamples extracted images for lighter processing.
- `split_subfolders.py`: splits frame folders into sequence subfolders.
- `first_frame.py`: collects first frames for annotation.
- `annotate_first_frame.py`: interactively annotates first-frame bounding boxes.
- `segment_with_boxes.py`: runs SAM2 tracking from bounding-box prompts and saves masks.
- `clustering_point_old.py`: converts tracked masks into representative point tracks.
- `data_aggregation.py`: packs image sequences and point tracks into LMDB.
- `inpaint_tag.py`: inpaints visual tags or gripper artifacts when needed.
- `shrink_demo_data.py`: rebuilds small demo zarr/LMDB datasets for public release checks.

Example flow-predictor preprocessing pipeline:

```bash
python scripts/data_processing/video2image.py --video_folder data/source_videos --output data/source_images --fps 0 --jpeg
python scripts/data_processing/downsample_images.py data/source_images --recursive
python scripts/data_processing/split_subfolders.py --path data/source_images
python scripts/data_processing/first_frame.py --source-dir data/source_images --output-dir data/source_images/first_frame
python scripts/data_processing/annotate_first_frame.py --image-folder data/source_images/first_frame --output-json data/annotations/boxes.json
python scripts/data_processing/segment_with_boxes.py --frames_dir data/source_images --output_dir data/pairs_data/segment --boxes_path data/annotations/boxes.json --recursion
python scripts/data_processing/clustering_point_old.py --segment-root data/pairs_data/segment --output-root data/pairs_data/point_track
python scripts/data_processing/data_aggregation.py --img_dir data/source_images --flow_dir data/pairs_data/point_track --lmdb_path data/predictor_lmdb
```

## Repository Layout

- `f2f_ap/`: F2F-AP models, dataloaders, trainers, and real-world workspace code.
- `configs/`: predictor, policy, task, and robot configuration files.
- `scripts/`: training, evaluation, demo-data shrinking, and preprocessing entry points.
- `data/mini_demo/`: small demo data for release sanity checks.
- `docs/`: figures used by this README.
- `third_party/`: vendored UMI and Diffusion Policy code used by this project.

## Acknowledgements

This release builds on UMI and Diffusion Policy. Please also follow their licenses and citation guidance when using the corresponding components.
