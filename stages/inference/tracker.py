import torch
import torch.nn.functional as F


class _OfflineCoTracker3:

    def __init__(self, opt, device):
        from cotracker.predictor import CoTrackerPredictor

        self.predictor = (
            CoTrackerPredictor(
                checkpoint=str(opt.cotracker_checkpoint),
                offline=True,
                v2=False,
                window_len=60,
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def to(self, device):
        self.predictor.to(device)
        return self

    @torch.no_grad()
    def __call__(self, video, queries, backward_tracking=True):
        batch, frames, _, height, width = video.shape
        target_h, target_w = self.predictor.interp_shape
        scaled = F.interpolate(
            video.flatten(0, 1).float(),
            (target_h, target_w),
            mode="bilinear",
            align_corners=True,
        ).reshape(batch, frames, 3, target_h, target_w)
        scale = queries.new_tensor(
            [(target_w - 1) / (width - 1), (target_h - 1) / (height - 1)]
        )
        normalized = queries.clone().float()
        normalized[..., 1:] *= scale
        requested = normalized.shape[1]
        from cotracker.models.core.model_utils import get_points_on_a_grid

        support = get_points_on_a_grid(6, (target_h, target_w), device=video.device)
        support = torch.cat([torch.zeros_like(support[..., :1]), support], dim=-1)
        normalized = torch.cat([normalized, support.expand(batch, -1, -1)], dim=1)
        tracks, visibility, confidence, _ = self.predictor.model(
            video=scaled, queries=normalized, iters=6
        )
        if backward_tracking:
            reversed_queries = normalized.clone()
            reversed_queries[..., 0] = frames - 1 - reversed_queries[..., 0]
            reverse_tracks, reverse_visibility, reverse_confidence, _ = (
                self.predictor.model(
                    video=scaled.flip(1), queries=reversed_queries, iters=6
                )
            )
            before_query = (
                torch.arange(frames, device=video.device)[None, :, None]
                < normalized[:, None, :, 0]
            )
            tracks = torch.where(
                before_query[..., None], reverse_tracks.flip(1), tracks
            )
            visibility = torch.where(
                before_query, reverse_visibility.flip(1), visibility
            )
            confidence = torch.where(
                before_query, reverse_confidence.flip(1), confidence
            )
        tracks, visibility, confidence = (
            tracks[:, :, :requested],
            visibility[:, :, :requested],
            confidence[:, :, :requested],
        )
        for index in range(batch):
            ids = torch.arange(requested, device=video.device)
            source = queries[index, :, 0].long()
            tracks[index, source, ids] = normalized[index, :requested, 1:]
            visibility[index, source, ids] = 1
            confidence[index, source, ids] = 1
        return (tracks / scale, visibility, confidence)
