import torch

from ultralytics import YOLO

image = "https://ultralytics.com/images/bus.jpg"
seg = YOLO("yolo26n-seg.pt")(image, retina_masks=True)[0]
depth = YOLO("yolo26n-depth.pt")(image)[0].depth.data  # (H, W) meters along the viewing axis

h, w = depth.shape
fx, fy, cx, cy = 1000.0, 1000.0, w / 2, h / 2  # replace with your camera's calibrated intrinsics

if seg.masks is not None:
    for mask, cls in zip(seg.masks.data.bool(), seg.boxes.cls):
        ys, xs = torch.where(mask & (depth > 0))  # valid depth pixels inside this mask
        if ys.numel() == 0:
            continue
        z = depth[ys, xs]
        z_lo, z_hi = z.quantile(z.new_tensor([0.05, 0.95]))
        keep = (z >= z_lo) & (z <= z_hi)  # drop the outer 5% depth tails
        pts = torch.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], dim=-1)[keep]  # (N, 3) X, Y, Z meters
        pos, lo, hi = pts.median(0).values, pts.min(0).values, pts.max(0).values
        print(
            f"{seg.names[int(cls)]}: at ({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f}) m, "
            f"X[{lo[0]:+.2f}, {hi[0]:+.2f}] Y[{lo[1]:+.2f}, {hi[1]:+.2f}] Z[{lo[2]:.2f}, {hi[2]:.2f}] m"
        )