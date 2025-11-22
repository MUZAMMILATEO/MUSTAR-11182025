import numpy as np
import dataclasses
from enum import Enum
from typing import Optional
import lietorch
import torch
import open3d as o3d
from mast3r_slam.mast3r_utils import resize_img
from mast3r_slam.config import config


class Mode(Enum):
    INIT = 0
    TRACKING = 1
    RELOC = 2
    TERMINATED = 3


@dataclasses.dataclass
class Frame:
    frame_id: int
    img: torch.Tensor
    img_shape: torch.Tensor
    img_true_shape: torch.Tensor
    uimg: torch.Tensor
    T_WC: lietorch.Sim3 = lietorch.Sim3.Identity(1)
    X_canon: Optional[torch.Tensor] = None
    C: Optional[torch.Tensor] = None
    feat: Optional[torch.Tensor] = None
    pos: Optional[torch.Tensor] = None
    N: int = 0
    N_updates: int = 0
    K: Optional[torch.Tensor] = None

    def get_score(self, C):
        filtering_score = config["tracking"]["filtering_score"]
        if filtering_score == "median":
            score = torch.median(C)  # Is this slower than mean? Is it worth it?
        elif filtering_score == "mean":
            score = torch.mean(C)
        return score

    def update_pointmap(self, X: torch.Tensor, C: torch.Tensor):
        filtering_mode = config["tracking"]["filtering_mode"]

        if self.N == 0:
            self.X_canon = X.clone()
            self.C = C.clone()
            self.N = 1
            self.N_updates = 1
            if filtering_mode == "best_score":
                self.score = self.get_score(C)
            return

        if filtering_mode == "first":
            if self.N_updates == 1:
                self.X_canon = X.clone()
                self.C = C.clone()
                self.N = 1
        elif filtering_mode == "recent":
            self.X_canon = X.clone()
            self.C = C.clone()
            self.N = 1
        elif filtering_mode == "best_score":
            new_score = self.get_score(C)
            if new_score > self.score:
                self.X_canon = X.clone()
                self.C = C.clone()
                self.N = 1
                self.score = new_score
        elif filtering_mode == "indep_conf":
            new_mask = C > self.C
            self.X_canon[new_mask.repeat(1, 3)] = X[new_mask.repeat(1, 3)]
            self.C[new_mask] = C[new_mask]
            self.N = 1
        elif filtering_mode == "weighted_pointmap":
            self.X_canon = ((self.C * self.X_canon) + (C * X)) / (self.C + C)
            self.C = self.C + C
            self.N += 1
        elif filtering_mode == "weighted_spherical":

            def cartesian_to_spherical(P):
                r = torch.linalg.norm(P, dim=-1, keepdim=True)
                x, y, z = torch.tensor_split(P, 3, dim=-1)
                phi = torch.atan2(y, x)
                theta = torch.acos(z / r)
                spherical = torch.cat((r, phi, theta), dim=-1)
                return spherical

            def spherical_to_cartesian(spherical):
                r, phi, theta = torch.tensor_split(spherical, 3, dim=-1)
                x = r * torch.sin(theta) * torch.cos(phi)
                y = r * torch.sin(theta) * torch.sin(phi)
                z = r * torch.cos(theta)
                P = torch.cat((x, y, z), dim=-1)
                return P

            spherical1 = cartesian_to_spherical(self.X_canon)
            spherical2 = cartesian_to_spherical(X)
            spherical = ((self.C * spherical1) + (C * spherical2)) / (self.C + C)

            self.X_canon = spherical_to_cartesian(spherical)
            self.C = self.C + C
            self.N += 1

        self.N_updates += 1
        return

    def get_average_conf(self):
        return self.C / self.N if self.C is not None else None
    

def to_device_frame(frame, device):
    # Move every tensor used in compute to the target device
    frame.img = frame.img.to(device)
    frame.img_shape = frame.img_shape.to(device)
    frame.img_true_shape = frame.img_true_shape.to(device)

    # T_WC is a Sim3; its .data is a tensor
    frame.T_WC = lietorch.Sim3(frame.T_WC.data.to(device))

    # Pointmap & features
    if frame.X_canon is not None:
        frame.X_canon = frame.X_canon.to(device)
    if frame.C is not None:
        frame.C = frame.C.to(device)
    if frame.feat is not None:
        frame.feat = frame.feat.to(device)
    if frame.pos is not None:
        frame.pos = frame.pos.to(device)

    # Intrinsics if present
    if hasattr(frame, "K") and frame.K is not None:
        frame.K = frame.K.to(device)

    return frame


def create_frame(i, img, T_WC, img_size=512, device="cuda:0"):
    img = resize_img(img, img_size)
    rgb = img["img"].to(device=device)
    img_shape = torch.tensor(img["true_shape"], device=device)
    img_true_shape = img_shape.clone()
    uimg = torch.from_numpy(img["unnormalized_img"].copy()) / 255.0
    downsample = config["dataset"]["img_downsample"]
    if downsample > 1:
        uimg = uimg[::downsample, ::downsample]
        img_shape = img_shape // downsample
    frame = Frame(i, rgb, img_shape, img_true_shape, uimg, T_WC)
    return frame


class SharedStates:
    def __init__(self, manager, h, w, dtype=torch.float32, device="cpu"):
        self.h, self.w = h, w
        self.dtype = dtype
        self.device = device
        dev = torch.device(self.device)

        self.lock = manager.RLock()
        self.paused = manager.Value("i", 0)
        self.mode = manager.Value("i", Mode.INIT)
        self.reloc_sem = manager.Value("i", 0)
        self.global_optimizer_tasks = manager.list()
        self.edges_ii = manager.list()
        self.edges_jj = manager.list()

        self.feat_dim = 1024
        self.num_patches = h * w // (16 * 16)

        # fmt:off
        # shared state for the current frame (used for reloc/visualization)
        self.dataset_idx = torch.zeros(1, device=dev, dtype=torch.int).share_memory_()
        self.img = torch.zeros(3, h, w, device=dev, dtype=dtype).share_memory_()
        self.uimg = torch.zeros(h, w, 3, device="cpu", dtype=dtype).share_memory_()
        self.img_shape = torch.zeros(1, 2, device=dev, dtype=torch.int).share_memory_()
        self.img_true_shape = torch.zeros(1, 2, device=dev, dtype=torch.int).share_memory_()
        self.T_WC = lietorch.Sim3.Identity(1, device=dev, dtype=dtype).data.share_memory_()
        self.X = torch.zeros(h * w, 3, device=dev, dtype=dtype).share_memory_()
        self.C = torch.zeros(h * w, 1, device=dev, dtype=dtype).share_memory_()
        self.feat = torch.zeros(1, self.num_patches, self.feat_dim, device=dev, dtype=dtype).share_memory_()
        self.pos = torch.zeros(1, self.num_patches, 2, device=dev, dtype=torch.long).share_memory_()
        # fmt: on

    def set_frame(self, frame):
        with self.lock:
            img_cpu = frame.img.detach().to("cpu")
            if img_cpu.dim() == 4 and img_cpu.size(0) == 1:
                img_cpu = img_cpu[0]
        
            self.dataset_idx[:] = int(frame.frame_id)
            self.img.copy_(              img_cpu.contiguous())
            self.uimg.copy_(             frame.uimg.detach().to("cpu").contiguous())
            self.img_shape.copy_(        frame.img_shape.detach().to("cpu").contiguous())
            self.img_true_shape.copy_(   frame.img_true_shape.detach().to("cpu").contiguous())
            self.T_WC.copy_(             frame.T_WC.data.detach().to("cpu").contiguous())
            self.X.copy_(                frame.X_canon.detach().to("cpu").contiguous())
            self.C.copy_(                frame.C.detach().to("cpu").contiguous())
            self.feat.copy_(             frame.feat.detach().to("cpu").contiguous())
            self.pos.copy_(              frame.pos.detach().to("cpu").contiguous())

    def get_frame(self):
        with self.lock:
            frame = Frame(
                int(self.dataset_idx[0]),
                self.img,
                self.img_shape,
                self.img_true_shape,
                self.uimg,
                lietorch.Sim3(self.T_WC),
            )
            frame.X_canon = self.X
            frame.C = self.C
            frame.feat = self.feat
            frame.pos = self.pos
            return frame

    def queue_global_optimization(self, idx):
        with self.lock:
            self.global_optimizer_tasks.append(idx)

    def queue_reloc(self):
        with self.lock:
            self.reloc_sem.value += 1

    def dequeue_reloc(self):
        with self.lock:
            if self.reloc_sem.value == 0:
                return
            self.reloc_sem.value -= 1

    def get_mode(self):
        with self.lock:
            return self.mode.value

    def set_mode(self, mode):
        with self.lock:
            self.mode.value = mode

    def pause(self):
        with self.lock:
            self.paused.value = 1

    def unpause(self):
        with self.lock:
            self.paused.value = 0

    def is_paused(self):
        with self.lock:
            return self.paused.value == 1


class SharedKeyframes:
    def __init__(self, manager, h, w, buffer=512, dtype=torch.float32, device="cpu"):
        self.lock = manager.RLock()
        self.n_size = manager.Value("i", 0)

        self.h, self.w = h, w
        self.buffer = buffer
        self.dtype = dtype
        self.device = device
        dev = torch.device(self.device)

        self.feat_dim = 1024
        self.num_patches = h * w // (16 * 16)

        # fmt:off
        self.dataset_idx = torch.zeros(buffer, device=dev, dtype=torch.int).share_memory_()
        self.img = torch.zeros(buffer, 3, h, w, device=dev, dtype=dtype).share_memory_()
        self.uimg = torch.zeros(buffer, h, w, 3, device="cpu", dtype=dtype).share_memory_()
        self.img_shape = torch.zeros(buffer, 1, 2, device=dev, dtype=torch.int).share_memory_()
        self.img_true_shape = torch.zeros(buffer, 1, 2, device=dev, dtype=torch.int).share_memory_()
        self.T_WC = torch.zeros(buffer, 1, lietorch.Sim3.embedded_dim, device=dev, dtype=dtype).share_memory_()
        self.X = torch.zeros(buffer, h * w, 3, device=dev, dtype=dtype).share_memory_()
        self.C = torch.zeros(buffer, h * w, 1, device=dev, dtype=dtype).share_memory_()
        self.N = torch.zeros(buffer, device=dev, dtype=torch.int).share_memory_()
        self.N_updates = torch.zeros(buffer, device=dev, dtype=torch.int).share_memory_()
        self.feat = torch.zeros(buffer, 1, self.num_patches, self.feat_dim, device=dev, dtype=dtype).share_memory_()
        self.pos = torch.zeros(buffer, 1, self.num_patches, 2, device=dev, dtype=torch.long).share_memory_()
        self.is_dirty = torch.zeros(buffer, 1, device=dev, dtype=torch.bool).share_memory_()
        self.K = torch.zeros(3, 3, device=dev, dtype=dtype).share_memory_()
        # fmt: on

    def __getitem__(self, idx) -> Frame:
        with self.lock:
            # put all of the data into a frame
            kf = Frame(
                int(self.dataset_idx[idx]),
                self.img[idx],
                self.img_shape[idx],
                self.img_true_shape[idx],
                self.uimg[idx],
                lietorch.Sim3(self.T_WC[idx]),
            )
            kf.X_canon = self.X[idx]
            kf.C = self.C[idx]
            kf.feat = self.feat[idx]
            kf.pos = self.pos[idx]
            kf.N = int(self.N[idx])
            kf.N_updates = int(self.N_updates[idx])
            if config["use_calib"]:
                kf.K = self.K
            return kf

    def __setitem__(self, idx, value: Frame) -> None:
        with self.lock:
            self.n_size.value = max(idx + 1, self.n_size.value)

            img_cpu = value.img.detach().to("cpu")
            if img_cpu.dim() == 4 and img_cpu.size(0) == 1:  # [1,3,H,W] -> [3,H,W]
                img_cpu = img_cpu[0]

            uimg_cpu = value.uimg.detach().to("cpu")
            # uimg is [H,W,3]; leave as-is (your buffer is [H,W,3])

            img_shape_cpu = value.img_shape.detach().to("cpu")
            if img_shape_cpu.dim() == 2 and img_shape_cpu.size(0) == 1:  # [1,2] is fine
                pass

            img_true_shape_cpu = value.img_true_shape.detach().to("cpu")

            T_WC_cpu = value.T_WC.data.detach().to("cpu")   # [1,D] fits your buffer

            X_cpu = value.X_canon.detach().to("cpu")        # [H*W,3]
            C_cpu = value.C.detach().to("cpu")              # [H*W,1]

            feat_cpu = value.feat.detach().to("cpu")        # usually [1,Np,D], matches buffer
            pos_cpu  = value.pos.detach().to("cpu")         # [1,Np,2]

            self.dataset_idx[idx]    = int(value.frame_id)
            self.img[idx].copy_(           img_cpu.contiguous())
            self.uimg[idx].copy_(          uimg_cpu.contiguous())
            self.img_shape[idx].copy_(     img_shape_cpu.contiguous())
            self.img_true_shape[idx].copy_(img_true_shape_cpu.contiguous())
            self.T_WC[idx].copy_(          T_WC_cpu.contiguous())
            self.X[idx].copy_(             X_cpu.contiguous())
            self.C[idx].copy_(             C_cpu.contiguous())
            self.feat[idx].copy_(          feat_cpu.contiguous())
            self.pos[idx].copy_(           pos_cpu.contiguous())
            self.N[idx]          = int(value.N)
            self.N_updates[idx]  = int(value.N_updates)
            self.is_dirty[idx]   = True
            return idx


    def __len__(self):
        with self.lock:
            return self.n_size.value

    def append(self, value: Frame):
        with self.lock:
            self[self.n_size.value] = value

    def pop_last(self):
        with self.lock:
            self.n_size.value -= 1

    def last_keyframe(self) -> Optional[Frame]:
        with self.lock:
            if self.n_size.value == 0:
                return None
            return self[self.n_size.value - 1]

    def update_T_WCs(self, T_WCs, idx) -> None:
        with self.lock:
            # idx can be a tensor (possibly CUDA) or a list
            if isinstance(idx, torch.Tensor):
                idx_cpu = idx.detach().to("cpu").long()
            else:
                idx_cpu = torch.as_tensor(idx, dtype=torch.long)

            # T_WCs is a lietorch.Sim3; move its underlying tensor to CPU
            T_cpu = T_WCs.data.detach().to("cpu").contiguous()

            # Write back into the shared CPU buffer
            self.T_WC[idx_cpu].copy_(T_cpu)

    def get_dirty_idx(self):
        with self.lock:
            idx = torch.where(self.is_dirty)[0]
            self.is_dirty[:] = False
            return idx

    def set_intrinsics(self, K):
        assert config["use_calib"]
        with self.lock:
            self.K.copy_(K.detach().to("cpu"))

    def get_intrinsics(self):
        assert config["use_calib"]
        with self.lock:
            return self.K
            

class SharedPointCloud:
    def __init__(self, manager, ply_file, device="cpu"):
        # Initialize a lock in case you need to update or access concurrently.
        self.lock = manager.RLock()
        # Load the point cloud data from the ply file.
        self.path_to_ply = ply_file
        self.point_cloud = self.load_ply(ply_file)
        # Optionally, you can move the data to a specific device or format it
        self.device = device

    def load_ply(self, file_path):
        # Using Open3D to read the point cloud
        pcd = o3d.io.read_point_cloud(file_path)
        points = np.asarray(pcd.points)    # shape: (N, 3)
        colors = np.asarray(pcd.colors)      # shape: (N, 3), values in [0, 1]
        return {"points": points, "colors": colors}

    def get_point_cloud(self):
        # Return a copy of the point cloud data safely.
        with self.lock:
            # You might return a copy if you worry about the data being modified elsewhere.
            return self.point_cloud.copy()