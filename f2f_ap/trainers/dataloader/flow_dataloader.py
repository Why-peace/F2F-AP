import torch
import lmdb
import pickle
from torch.utils.data import Dataset, DataLoader
from diffusion_policy.common.cv2_util import random_paste_finger_mask


def get_dataloader(dataset, mode, num_workers, batch_size):
    loader = DataLoader(
        dataset,
        shuffle=(mode == "train"),
        pin_memory=True,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False,
    )
    return loader

class FlowDataset(Dataset):
    def __init__(
        self, lmdb_path, img_size, seq_len=12, horizon=15, 
        downsample_steps=1, finger_path=None, hm_size=56, sigma=1.0,
        align_horizon=False
    ):
        """
        pt_path: dataset .pt file
        """
        super().__init__()
        self.lmdb_path = lmdb_path
        self.env = None

        # Read metadata temporarily
        temp_env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        with temp_env.begin(write=False) as txn:
            key = f"length".encode("ascii")
            self.length = pickle.loads(txn.get(key))
        temp_env.close()
        
        # global index map
        self.seq_len = seq_len
        # Legacy configs counted the current frame as the first sample.
        intervals = horizon if align_horizon else horizon - 1
        if intervals < 0 or downsample_steps <= 0:
            raise ValueError('Invalid flow prediction horizon or stride')
        self.future_offset = intervals * downsample_steps
        self.img_size = img_size
        self.finger_path = finger_path
        self.hm_size = hm_size
        self.sigma = sigma
        self.stride = img_size / hm_size
        self.index_map = []
        for name, length in self.length.items():
            for i in range(0, length):
                self.index_map.append((name, i))
        
        self.downsample_steps = downsample_steps
        self.eye_matrix = torch.eye(4).to(torch.float32) * 1025

        # Precompute grids
        y_range = torch.arange(hm_size, dtype=torch.float32)
        x_range = torch.arange(hm_size, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing='ij')
        self.grid_y = grid_y
        self.grid_x = grid_x

    def __len__(self):
        length = 0
        for v in self.length.values():
            length += v
        return length

    def _generate_heatmap_gt(self, start_coords, flow_values):
        """
        start_coords: [4, 2] (0-224)
        flow_values: [4, 2] (dx, dy)
        """
        Hp, Wp = self.hm_size, self.hm_size
        stride = self.stride

        ctx_cty = start_coords / stride  # shape: [4, 2]

        gt_coords_lr = torch.clamp(ctx_cty.long(), 0, Hp - 1) # [4, 2]
        gt_offset_vals = ctx_cty - gt_coords_lr.float()       # [4, 2]
        gt_flow_vals = flow_values.float()                    # [4, 2]

        # Use precomputed grids
        grid_y, grid_x = self.grid_y, self.grid_x

        dist_matrix = torch.cdist(ctx_cty, ctx_cty) # [4, 4]
        self.eye_matrix = self.eye_matrix.to(device=dist_matrix.device, dtype=dist_matrix.dtype)
        dist_matrix = dist_matrix + self.eye_matrix
        min_dist = dist_matrix.min()
        adaptive_sigma = torch.clamp(min_dist * 0.3, min=1.0, max=self.sigma)
        
        ctx_int = gt_coords_lr[:, 0:1].float()
        cty_int = gt_coords_lr[:, 1:2].float()
        dist_sq = (grid_x.unsqueeze(0) - ctx_int.view(-1, 1, 1))**2 + \
                (grid_y.unsqueeze(0) - cty_int.view(-1, 1, 1))**2
        all_hms = torch.exp(-dist_sq / (2 * adaptive_sigma**2)) # [4, Hp, Wp]
        gt_hm, _ = torch.max(all_hms, dim=0, keepdim=True)

        return gt_hm, gt_coords_lr, gt_offset_vals, gt_flow_vals
    
    def __getitem__(self, idx):
        if self.env is None:
            self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

        dataset_name, local_idx = self.index_map[idx]
        # shape: 12 × H x W × C
        with self.env.begin(write=False, buffers=True) as txn:
            imgs = []
            for j in range((self.seq_len-1) * self.downsample_steps, -1, -self.downsample_steps):
                fetch_idx = max(0, local_idx - j)
                key = f"{dataset_name}_img_{fetch_idx:05d}".encode("ascii")
                img = pickle.loads(txn.get(key))
                imgs.append(img)
            if dataset_name > 999 and self.finger_path and torch.rand(1) < 0.75:
                imgs = random_paste_finger_mask(imgs, self.finger_path)
            imgs = torch.stack(imgs, dim=0)  # [seq_len, H, W, C]
            
            end_idx = min(local_idx + self.future_offset, self.length[dataset_name] - 1)
            end_key = f"{dataset_name}_flow_{end_idx:05d}".encode("ascii")
            begin_key = f"{dataset_name}_flow_{local_idx:05d}".encode("ascii")
            coords_begin = pickle.loads(txn.get(begin_key)) # [4, 2]
            coords_end = pickle.loads(txn.get(end_key))     # [4, 2]
            pixel_flow = coords_end - coords_begin

        return {
            'imgs': imgs,
            'coords_begin': coords_begin,
            'pixel_flow': pixel_flow
        }

    def __del__(self):
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()