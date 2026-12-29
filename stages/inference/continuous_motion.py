from __future__ import annotations
import torch
import torch.nn.functional as F
from stages.inference.color_space import linear_to_srgb, srgb_to_linear


def covariance(gs):
    w, x, y, z = F.normalize(gs[:, 7:11].float(), dim=-1).unbind(-1)
    rotation = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(-1, 3, 3)
    scaled = rotation * gs[:, None, 4:7].float()
    return scaled @ scaled.transpose(-1, -2)


def _matrix_quaternion(m):
    a, b, c = (m[:, 0, 0], m[:, 1, 1], m[:, 2, 2])
    squared = torch.stack(
        (1 + a + b + c, 1 + a - b - c, 1 - a + b - c, 1 - a - b + c), -1
    ).clamp_min(0)
    candidates = torch.stack(
        (
            torch.stack(
                (
                    squared[:, 0],
                    m[:, 2, 1] - m[:, 1, 2],
                    m[:, 0, 2] - m[:, 2, 0],
                    m[:, 1, 0] - m[:, 0, 1],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[:, 2, 1] - m[:, 1, 2],
                    squared[:, 1],
                    m[:, 1, 0] + m[:, 0, 1],
                    m[:, 0, 2] + m[:, 2, 0],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[:, 0, 2] - m[:, 2, 0],
                    m[:, 1, 0] + m[:, 0, 1],
                    squared[:, 2],
                    m[:, 2, 1] + m[:, 1, 2],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[:, 1, 0] - m[:, 0, 1],
                    m[:, 2, 0] + m[:, 0, 2],
                    m[:, 2, 1] + m[:, 1, 2],
                    squared[:, 3],
                ),
                -1,
            ),
        ),
        1,
    )
    return F.normalize(
        candidates[torch.arange(len(m), device=m.device), squared.argmax(-1)], dim=-1
    )


def prepare_pairs(scene, interval, partners):
    li, ri = (interval["left_indices"], interval["right_indices"])
    left = (partners >= 0).nonzero(as_tuple=True)[0]
    reverse = torch.full(
        (len(scene.gaussians),), -1, dtype=torch.long, device=li.device
    )
    reverse[ri] = torch.arange(len(ri), device=li.device)
    right = reverse[partners[left]]
    a, b = (scene.gaussians[li[left]].float(), scene.gaussians[ri[right]].float())
    ld, rd = (interval["left_delta"][left], interval["right_delta"][right])
    tolerance = 3 * torch.maximum(a[:, 4:7].amax(-1), b[:, 4:7].amax(-1))
    good = (a[:, :3] + ld - b[:, :3]).norm(dim=-1) <= tolerance
    good &= (b[:, :3] + rd - a[:, :3]).norm(dim=-1) <= tolerance
    good &= (ld + rd).norm(dim=-1) <= tolerance
    ca, cb = (covariance(a), covariance(b))
    unit = torch.maximum(
        ca.diagonal(dim1=-2, dim2=-1).amax(-1), cb.diagonal(dim1=-2, dim2=-1).amax(-1)
    ).clamp_min(torch.finfo(ca.dtype).tiny)
    ca, cb = (ca / unit[:, None, None], cb / unit[:, None, None])
    chol, info = torch.linalg.cholesky_ex(ca)
    valid = info == 0
    good &= valid
    shape_good = torch.zeros_like(good)
    if valid.any():
        inv = torch.linalg.inv(chol[valid])
        relative = inv @ cb[valid] @ inv.transpose(-1, -2)
        eigen = torch.linalg.eigvalsh(relative)
        shape_good[valid] = (eigen[:, 0] >= 1 / 16) & (eigen[:, -1] <= 16)
    good &= shape_good
    interval["pair_left"] = left[good]
    interval["pair_right"] = right[good]


def selection(scene, interval, threshold=0.0):
    left, right = (interval["left_indices"], interval["right_indices"])
    kl = scene.gaussians[left, 3] >= threshold
    kr = scene.gaussians[right, 3] >= threshold
    pl, pr = (interval["pair_left"], interval["pair_right"])
    keep = kl[pl] & kr[pr]
    pl, pr = (pl[keep], pr[keep])
    kl[pl], kr[pr] = (False, False)
    return (pl, pr, kl.nonzero(as_tuple=True)[0], kr.nonzero(as_tuple=True)[0])


def interpolate(scene, interval, amount, opacity_threshold=0.0):
    pl, pr, ul, ur = selection(scene, interval, opacity_threshold)
    li, ri = (interval["left_indices"], interval["right_indices"])
    a, b = (scene.gaussians[li[pl]].float(), scene.gaussians[ri[pr]].float())
    paired = torch.lerp(a, b, amount)
    if len(paired):
        cov = torch.lerp(covariance(a), covariance(b), amount)
        eigen, rotation = torch.linalg.eigh(cov)
        rotation[:, :, 0] *= torch.linalg.det(rotation)[:, None]
        paired[:, 4:7] = eigen.clamp_min(torch.finfo(eigen.dtype).tiny).sqrt()
        paired[:, 7:11] = _matrix_quaternion(rotation)
        paired[:, 11:14] = linear_to_srgb(
            torch.lerp(srgb_to_linear(a[:, 11:14]), srgb_to_linear(b[:, 11:14]), amount)
        ).clamp(0, 1)
    left, right = (
        scene.gaussians[li[ul]].float().clone(),
        scene.gaussians[ri[ur]].float().clone(),
    )
    left[:, :3] += amount * interval["left_delta"][ul]
    right[:, :3] += (1 - amount) * interval["right_delta"][ur]
    weight = amount * amount * (3 - 2 * amount)
    left[:, 3] *= 1 - weight
    right[:, 3] *= weight
    return torch.cat((paired, left, right))
