import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


@dataclass
class LaneResult:
    center_offset: float
    lane_points: list
    latency_ms: dict


class UFLDWrapper:
    def __init__(
        self,
        ufld_dir,
        model_path,
        dataset="Tusimple",
        backbone="18",
        griding_num=100,
        num_lanes=4,
        device="cpu",
    ):
        self.ufld_dir = Path(ufld_dir).expanduser().resolve()
        self.model_path = Path(model_path).expanduser().resolve()
        self.dataset = dataset
        self.backbone = backbone
        self.griding_num = int(griding_num)
        self.num_lanes = int(num_lanes)
        self.device = torch.device(device)

        if str(self.ufld_dir) not in sys.path:
            sys.path.insert(0, str(self.ufld_dir))

        from data.constant import tusimple_row_anchor, culane_row_anchor
        from model.model import parsingNet

        if self.dataset.lower() == "tusimple":
            self.row_anchor = tusimple_row_anchor
        elif self.dataset.lower() == "culane":
            self.row_anchor = culane_row_anchor
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset}")

        cls_dim = (self.griding_num + 1, len(self.row_anchor), self.num_lanes)

        self.net = parsingNet(
            pretrained=False,
            backbone=self.backbone,
            cls_dim=cls_dim,
            use_aux=False,
        ).to(self.device)

        checkpoint = torch.load(str(self.model_path), map_location=self.device)

        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.net.load_state_dict(state_dict, strict=False)
        self.net.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((288, 800)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def infer(self, image: Image.Image):
        t0 = time.perf_counter()

        image = image.convert("RGB")
        original_w, original_h = image.size

        t1 = time.perf_counter()

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        t2 = time.perf_counter()

        with torch.no_grad():
            output = self.net(input_tensor)

        if isinstance(output, (tuple, list)):
            output = output[0]

        output = output.detach().cpu().numpy()[0]

        t3 = time.perf_counter()

        lane_points = self._decode_output(output, original_w, original_h)
        center_offset = self._estimate_center_offset(lane_points, original_w, original_h)

        t4 = time.perf_counter()

        return LaneResult(
            center_offset=center_offset,
            lane_points=lane_points,
            latency_ms={
                "prepare": (t1 - t0) * 1000.0,
                "preprocess": (t2 - t1) * 1000.0,
                "inference": (t3 - t2) * 1000.0,
                "postprocess": (t4 - t3) * 1000.0,
                "total": (t4 - t0) * 1000.0,
            },
        )

    def _decode_output(self, output, original_w, original_h):
        import scipy.special

        col_sample = np.linspace(0, 800 - 1, self.griding_num)
        col_sample_w = col_sample[1] - col_sample[0]

        output = output[:, ::-1, :]

        prob = scipy.special.softmax(output[:-1, :, :], axis=0)
        idx = np.arange(self.griding_num) + 1
        idx = idx.reshape(-1, 1, 1)

        loc = np.sum(prob * idx, axis=0)
        out_argmax = np.argmax(output, axis=0)

        loc[out_argmax == self.griding_num] = 0

        lanes = []
        reversed_rows = list(reversed(self.row_anchor))

        for lane_idx in range(loc.shape[1]):
            points = []

            for row_idx, row_y in enumerate(reversed_rows):
                grid_x = loc[row_idx, lane_idx]

                if grid_x <= 0:
                    continue

                x = int(grid_x * col_sample_w * original_w / 800.0) - 1
                y = int(row_y * original_h / 720.0)

                points.append((x, y))

            lanes.append(points)

        return lanes

    def _estimate_center_offset(self, lanes, original_w, original_h):
        target_y = int(original_h * 0.85)
        image_center = original_w / 2.0

        x_candidates = []

        for lane in lanes:
            if len(lane) < 2:
                continue

            closest_point = min(lane, key=lambda p: abs(p[1] - target_y))

            if abs(closest_point[1] - target_y) < original_h * 0.2:
                x_candidates.append(closest_point[0])

        if len(x_candidates) < 2:
            return 0.0

        x_candidates = sorted(x_candidates)

        left_candidates = [x for x in x_candidates if x < image_center]
        right_candidates = [x for x in x_candidates if x >= image_center]

        if not left_candidates or not right_candidates:
            return 0.0

        left_x = max(left_candidates)
        right_x = min(right_candidates)

        lane_center = (left_x + right_x) / 2.0
        center_offset = (lane_center - image_center) / image_center

        return float(center_offset)