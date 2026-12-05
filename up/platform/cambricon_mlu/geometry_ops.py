"""UP 3D box geometry and point pooling on the input device."""

import torch


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _local_xy(delta, angle):
    c, s = angle.cos(), angle.sin()
    x, y = delta.unbind(-1)
    return torch.stack((x * c + y * s, -x * s + y * c), dim=-1)


def _corners(boxes):
    signs = boxes.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    local = signs * boxes[:, None, 3:5] / 2
    return _local_xy(local, -boxes[:, None, 6]) + boxes[:, None, :2]


def _inside_xy(points, boxes):
    local = _local_xy(points - boxes[..., :2], boxes[..., 6])
    return (local.abs() < boxes[..., 3:5] / 2 + 0.01).all(-1)


def _next_vertex(vertices):
    # Avoid the MLU roll path for a contiguous polygon with singleton batch axes.
    return torch.cat((vertices[..., 1:, :], vertices[..., :1, :]), dim=-2)


def _pair_overlap(a, b):
    ac = _corners(a)[:, None]
    bc = _corners(b)[None, :]
    # Clip the intersection polygon via corners inside the other box plus edge crossings.
    valid_a = _inside_xy(ac, b[None, :, None])
    valid_b = _inside_xy(bc, a[:, None, None])
    ap, bp = ac.unsqueeze(-2), bc.unsqueeze(-3)
    av = (_next_vertex(ac) - ac).unsqueeze(-2)
    bv = (_next_vertex(bc) - bc).unsqueeze(-3)
    delta = bp - ap
    den = _cross(av, bv)
    safe_den = torch.where(den != 0, den, 1)
    t, u = _cross(delta, bv) / safe_den, _cross(delta, av) / safe_den
    crossing = (den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
    cuts = (ap + t.unsqueeze(-1) * av).flatten(-3, -2)
    points = torch.cat(
        (ac.expand(-1, len(b), -1, -1), bc.expand(len(a), -1, -1, -1), cuts), dim=-2
    )
    valid = torch.cat((valid_a, valid_b, crossing.flatten(-2)), dim=-1)
    center = points.masked_fill(~valid.unsqueeze(-1), 0).sum(-2) / valid.sum(
        -1, keepdim=True
    ).clamp_min(1)
    points = points - center.unsqueeze(-2)
    x, y = points.unbind(-1)
    order = torch.atan2(y, x).masked_fill(~valid, float("inf")).argsort(dim=-1)
    points = points.gather(-2, order.unsqueeze(-1).expand_as(points))
    keep = valid.gather(-1, order)
    points = torch.where(keep.unsqueeze(-1), points, points[..., :1, :])
    area = _cross(points, _next_vertex(points)).sum(-1).abs() * 0.5
    return area.masked_fill(valid.sum(-1) < 3, 0)


@torch.no_grad()
def _bev_overlap(a, b):
    if not len(a) or not len(b):
        return a.new_zeros((len(a), len(b)))
    # Bound the per-tile storage for the intersection candidates.
    return torch.cat(
        [
            torch.cat([_pair_overlap(rows, cols) for cols in b.split(64)], dim=1)
            for rows in a.split(64)
        ],
        dim=0,
    )


def _area(boxes):
    return boxes[:, 3] * boxes[:, 4]


@torch.no_grad()
def bev_iou(boxes_a, boxes_b):
    inter = _bev_overlap(boxes_a, boxes_b)
    union = _area(boxes_a)[:, None] + _area(boxes_b)[None, :] - inter
    return inter / union.clamp_min(1e-8)


def iou3d(boxes_a, boxes_b):
    below = torch.maximum(
        (boxes_a[:, 2] - boxes_a[:, 5] / 2)[:, None],
        (boxes_b[:, 2] - boxes_b[:, 5] / 2)[None, :],
    )
    above = torch.minimum(
        (boxes_a[:, 2] + boxes_a[:, 5] / 2)[:, None],
        (boxes_b[:, 2] + boxes_b[:, 5] / 2)[None, :],
    )
    inter = _bev_overlap(boxes_a, boxes_b) * (above - below).clamp_min(0)
    vol_a = _area(boxes_a) * boxes_a[:, 5]
    vol_b = _area(boxes_b) * boxes_b[:, 5]
    return inter / (vol_a[:, None] + vol_b[None, :] - inter).clamp_min(1e-6)


def _normal_iou(a, b):
    a_low, b_low = a[:, None, :2] - a[:, None, 3:5] / 2, b[:, :2] - b[:, 3:5] / 2
    a_high, b_high = a[:, None, :2] + a[:, None, 3:5] / 2, b[:, :2] + b[:, 3:5] / 2
    inter = (torch.minimum(a_high, b_high) - torch.maximum(a_low, b_low)).clamp_min(0)
    area = inter[..., 0] * inter[..., 1]
    return area / (_area(a)[:, None] + _area(b)[None, :] - area).clamp_min(1e-8)


@torch.no_grad()
def _nms(boxes, scores, threshold, metric, pre_maxsize=None):
    order = scores.sort(descending=True).indices
    if pre_maxsize is not None:
        order = order[:pre_maxsize]
    kept = []
    while order.numel():
        head, rest = order[:1], order[1:]
        kept.append(head)
        order = rest[~(metric(boxes[head], boxes[rest]).flatten() > threshold)]
    return (torch.cat(kept) if kept else order).contiguous(), None


def nms3d(boxes, scores, thresh, pre_maxsize=None, **kwargs):
    return _nms(boxes, scores, thresh, bev_iou, pre_maxsize)


def nms3d_normal(boxes, scores, thresh, **kwargs):
    return _nms(boxes, scores, thresh, _normal_iou)


def _local_points(points, boxes):
    delta = points[..., None, :, :] - boxes[..., :, None, :3]
    local = _local_xy(delta[..., :2], boxes[..., :, None, 6])
    half = boxes[..., :, None, 3:6] / 2
    inside = (local.abs() < half[..., :2] + 1e-5).all(-1) & (
        delta[..., 2].abs() <= half[..., 2]
    )
    return torch.cat((local, delta[..., 2:3]), dim=-1), inside


@torch.no_grad()
def points_in_boxes(points, boxes):
    batch, count, _ = points.shape
    num_boxes = boxes.shape[1]
    result = points.new_full((batch, count), -1, dtype=torch.int32)
    for start in range(0, num_boxes, 32):
        _, inside = _local_points(points, boxes[:, start : start + 32])
        hit, index = inside.int().max(dim=1)
        result = torch.where((result < 0) & hit.bool(), index.int() + start, result)
    return result


def roiaware(rois, pts, pts_feature, out_size, max_pts_each_voxel, pool_method):
    if pool_method not in {"avg", "max"}:
        raise ValueError("RoIAware pooling method must be avg or max")
    nx, ny, nz = (out_size,) * 3 if isinstance(out_size, int) else out_size
    voxels = nx * ny * nz
    channels = pts_feature.shape[1]
    # One entry is reserved for the number of pooled points, as in the CUDA buffer.
    capacity = max_pts_each_voxel - 1
    empty = pts_feature[:0].sum().expand(voxels, channels)
    if not len(rois) or not len(pts) or capacity <= 0:
        return (
            empty.unsqueeze(0)
            .expand(len(rois), -1, -1)
            .reshape(len(rois), nx, ny, nz, channels)
        )

    size = pts.new_tensor([nx, ny, nz])
    point_idx = torch.arange(len(pts), device=pts.device)
    output = []
    for roi in rois.detach().unsqueeze(1):
        with torch.no_grad():
            local, inside = _local_points(pts.detach(), roi)
            selected = point_idx[inside[0]]
            coords = (local[0, selected] + roi[0, 3:6] / 2) / (roi[0, 3:6] / size)
            coords = torch.minimum(coords.trunc().clamp_min(0), size - 1).long()
            voxel = (coords[:, 0] * ny + coords[:, 1]) * nz + coords[:, 2]
            order = (voxel * len(pts) + selected).argsort()
            voxel, selected = voxel[order], selected[order]
            index = torch.arange(len(voxel), device=pts.device)
            starts = torch.cat(
                (index[:1], torch.where(voxel[1:] != voxel[:-1], index[1:], 0))
            )
            rank = index - starts.cummax(0).values
            valid = rank < capacity
            voxel, rank, selected = voxel[valid], rank[valid], selected[valid]

        if not len(voxel):
            output.append(empty)
            continue
        if pool_method == "avg":
            values = pts_feature[selected]
            sums = pts_feature.new_zeros((voxels, channels)).index_add(0, voxel, values)
            counts = pts_feature.new_zeros(voxels).index_add(
                0, voxel, torch.ones_like(voxel, dtype=pts_feature.dtype)
            )
            output.append(sums / counts.clamp_min(1)[:, None])
        else:
            # Avoid scatter max tie gradients. Slots are in the original point order.
            slots = rank + voxel * capacity
            values = pts_feature.new_full((voxels * capacity, channels), -float("inf"))
            values = values.index_copy(0, slots, pts_feature[selected])
            maximum = values.view(voxels, capacity, channels).max(1).values
            present = torch.zeros(voxels, dtype=torch.bool, device=pts.device)
            present[voxel] = True
            output.append(maximum.masked_fill(~present[:, None], 0))
    return torch.stack(output).reshape(len(rois), nx, ny, nz, channels)


def roipoint(points, point_features, boxes3d, pool_extra_width, num_sampled_points=512):
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (points, point_features, boxes3d)
    ):
        raise NotImplementedError("UP RoIPointPool3d does not support backward")
    batch, count, _ = points.shape
    num_boxes = boxes3d.shape[1]
    channels = point_features.shape[-1]
    if not count or not num_boxes:
        return (
            points.new_zeros((batch, num_boxes, num_sampled_points, channels + 3)),
            points.new_ones((batch, num_boxes), dtype=torch.int32),
        )

    boxes = boxes3d.clone()
    boxes[..., 3:6] += boxes.new_tensor(pool_extra_width)
    _, inside = _local_points(points, boxes)
    point_index = torch.arange(count, device=points.device)
    # First points in input order, cyclically repeated for short ROIs.
    sorted_indices = torch.where(inside, point_index, count).sort(dim=-1).values
    valid_count = inside.sum(-1)
    positions = torch.arange(
        num_sampled_points, device=points.device
    ) % valid_count.clamp_min(1).unsqueeze(-1)
    sampled = sorted_indices.gather(-1, positions).clamp_max(count - 1)
    features = torch.cat((points, point_features), dim=-1)
    pooled = features[torch.arange(batch, device=points.device)[:, None, None], sampled]
    empty = valid_count == 0
    return pooled.masked_fill(empty[..., None, None], 0), empty.int()
