"""Validate MLU590 C++ operator contracts against independent oracles."""

import os
import math
import traceback

import torch
import torch_mlu
from torchvision.ops import deform_conv2d, roi_align as tv_roi
from up.platform.cambricon_mlu.geometry_ops import _corners
from up.runtime import setup_runtime

os.environ["UP_MLU_CPP_OPS"] = "1"
runtime = setup_runtime({"runtime": {"platform": "cambricon_mlu"}})
runtime.set_device(0)
f = g = r = runtime.native_ops
capabilities = runtime.native_ops.capabilities()
assert len(capabilities) == 16 and all(x["implemented"] for x in capabilities.values())
assert all(item["provider"].rsplit(".", 1)[-1].startswith("cpp_") for item in capabilities.values())
print("NativeOps", capabilities, flush=True)
torch.manual_seed(278)
failed = []


def same(actual, expected, rtol=1e-4, atol=1e-5):
    assert actual.device.type == "mlu", actual.device
    torch.testing.assert_close(actual.detach().cpu(), torch.as_tensor(expected), rtol=rtol, atol=atol)


def pair(measure, oracle, x, *args):
    tensor = x.clone().mlu().requires_grad_()
    ref = x.clone().requires_grad_()
    actual, expected = measure(tensor, *args), oracle(ref, *args)
    same(actual, expected)
    upstream = torch.randn_like(expected)
    (actual * upstream.mlu()).sum().backward()
    (expected * upstream).sum().backward()
    same(tensor.grad, ref.grad)


def roi_align():
    x = torch.rand(2, 2, 7, 9)
    rois = torch.tensor([[1, -.1, .6, 4.4, 6.], [0, 3.1, 2.8, 7.2, 7.8]])
    for aligned in (False, True):
        for ratio in (-1, 2):
            pair(lambda a: r.roi_align(a, rois.mlu().requires_grad_(), 2, 3, .75, ratio,
                                       "AVG", aligned=aligned),
                 lambda a: tv_roi(a, rois, (2, 3), .75, ratio, aligned), x)
    empty = r.roi_align(x.mlu().requires_grad_(), rois[:0].mlu(), 2, 3, .75, 2, "AVG", aligned=True)
    assert empty.shape == (0, 2, 2, 3)
    empty.sum().backward()


def deform():
    for cin, cout, group, dg, kernel, stride, pad, dilation in (
            (2, 3, 1, 1, (3, 2), (1, 1), (1, 0), (1, 1)),
            (4, 4, 2, 2, (2, 2), (2, 1), (1, 1), (2, 1))):
        h, w = 7, 8
        oh, ow = [(size+2*p-d*(k-1)-1)//s+1 for size,p,d,k,s in zip((h,w),pad,dilation,kernel,stride)]
        a = [torch.rand(2, cin, h, w), torch.rand(2, 2*dg*math.prod(kernel), oh, ow)*.5-.25,
             torch.rand(cout, cin//group, *kernel)]
        m = [x.mlu().requires_grad_() for x in a]
        c = [x.requires_grad_() for x in a]
        actual = r.deform_conv(*m, cout, kernel, stride, pad, dilation, group, dg)
        expected = deform_conv2d(*c, stride=stride, padding=pad, dilation=dilation)
        same(actual, expected)
        delta = torch.rand_like(expected)
        (delta.mlu()*actual).sum().backward()
        (delta*expected).sum().backward()
        for s,t in zip(m,c):
            same(s.grad,t.grad)


def ps_pool():
    base = torch.arange(16.).reshape(4,4)
    x = torch.stack([base + 100*k for k in range(4)]).unsqueeze(0)
    roi = torch.tensor([[0.,0,0,3,3]])
    oracle = lambda a: torch.stack((a[0,0,:2,:2].mean(), a[0,1,:2,2:].mean(),
                                     a[0,2,2:,:2].mean(), a[0,3,2:,2:].mean())).reshape(1,1,2,2)
    pair(lambda a: r.psroi_pool(a, roi.mlu().requires_grad_(), 2, 1., 1), oracle, x)
    pair(lambda a: r.psroi_pool(a, roi[:0].mlu(), 2, 1., 1), lambda a: a.flatten()[:0].view(0,1,2,2), x)


def ps_align():
    base = torch.arange(16.).reshape(4,4)
    x = torch.stack([base + 100*k for k in range(4)]).unsqueeze(0)
    roi = torch.tensor([[0.,0,0,3,3]])
    def oracle(a):
        return torch.stack((a[0,0,1:3,1:3].mean(), a[0,1,1:3,3].mean(),
                            a[0,2,3,1:3].mean(), a[0,3,3,3])).reshape(1,1,2,2)
    for ratio in (0, 2):
        pair(lambda a: r.psroi_align(a, roi.mlu().requires_grad_(), 2, 1., 1, ratio), oracle, x)
    pair(lambda a: r.psroi_align(a, roi[:0].mlu(), 2, 1., 1, 2),
         lambda a: a.flatten()[:0].view(0,1,2,2), x)


labels = torch.tensor([0, 1, -1, 2], dtype=torch.int32)
norm = torch.tensor([2.])
logits = torch.rand((4,3)) * 4 - 2


def softmax():
    def oracle(a):
        p = a.softmax(-1)
        loss = sum(-((1-p[i,t])**2)*p[i,t].log()*(.75 if t==0 else .25)
                   for i,t in enumerate(labels.tolist()) if t>=0)
        return (loss/2).reshape(1)
    pair(lambda a: f.softmax_focal(a, labels.mlu(), norm.mlu(), 2., .25, 3), oracle, logits)


def cross_focal():
    table = torch.tensor([2, 2, 1, 0, 2, 3, 2], dtype=torch.int32)
    def oracle(a):
        terms = []
        for i,t in enumerate(labels.tolist()):
            for j in range(1,4):
                p = a[i,j-1].sigmoid()
                if t == j:
                    terms.append(-.25 * ((1-p)**2) * p.log())
                elif t != -1 and (j,t) not in {(1,0),(3,2)}:
                    terms.append(-.75 * (p**2) * (1-p).log())
        return (torch.stack(terms).sum()/2).reshape(1)
    for reduction in ("none","sum"):
        pair(lambda a: f.cross_focal(a, labels.mlu(), norm.mlu(), 2., .25, 3, table.mlu(), reduction),
             oracle, logits)


src = torch.tensor([[0.,0,0,4,2,2,0], [0.,0,0,4,2,2,math.pi/2], [8.,0,0,4,2,2,0]])


def bev():
    expected = torch.tensor([[1.,1/3,0],[1/3,1.,0],[0,0,1.]])
    same(g.bev_iou(src.mlu(),src.mlu()),expected)
    same(g.bev_iou(src[:0].mlu(),src.mlu()),torch.empty((0,3)))
    same(g.bev_iou(src[:1].mlu(),src[1:2].mlu()),torch.tensor([[1/3]]))
    try:
        from shapely.geometry import Polygon
    except ImportError:
        return
    a = torch.rand(37,7)*4-2
    b = torch.rand(43,7)*4-2
    a[:,3:6].abs_().add_(.25)
    b[:,3:6].abs_().add_(.25)
    polys_a, polys_b = [[Polygon(c.tolist()) for c in _corners(t)] for t in (a,b)]
    expected = torch.tensor([[p.intersection(q).area/p.union(q).area for q in polys_b] for p in polys_a])
    # The original CUDA implementation admits corners within a 0.01 tolerance.
    same(g.bev_iou(a.mlu(), b.mlu()), expected, rtol=0.01, atol=0.002)


def iou():
    a = src[:1].clone()
    b = src[1:2].clone()
    b[:,2] = .5
    def oracle(x):
        height = (torch.minimum(x[:,2]+x[:,5]/2,b[:,2]+b[:,5]/2)
                  - torch.maximum(x[:,2]-x[:,5]/2,b[:,2]-b[:,5]/2)).clamp_min(0)
        inter = 4 * height
        return (inter/((x[:,3:6].prod(1)+b[:,3:6].prod(1))-inter)).reshape(1,1)
    pair(lambda x: g.iou3d(x,b.mlu()), oracle, a)


def nms_rotated():
    scores = torch.tensor([.9,.8,.7]).mlu()
    original = src.mlu()
    for thresh, pre, expected in ((.4,None,[0,1,2]),(.3,None,[0,2]),(.4,2,[0,1]),(.4,0,[])):
        keep, aux = g.nms3d(original,scores,thresh,pre)
        assert aux is None
        same(keep,torch.tensor(expected,dtype=torch.long))


def nms_normal():
    keep, aux = g.nms3d_normal(src.mlu(),torch.tensor([.9,.8,.7]).mlu(),.4)
    assert aux is None
    same(keep,torch.tensor([0,2]))


points = torch.tensor([[[.1,0,0],[.2,0,0],[.3,0,0],[0,1.8,0],[30,0,0],[-2,0,1]]])
attrs = torch.tensor([[[1.,4.],[3.,4.],[9.,8.],[5.,2.],[7.,4.],[0.,2.]]])


def point_query():
    same(g.points_in_boxes(points.mlu(),src.mlu()[None]),torch.tensor([[0,0,0,1,-1,0]],dtype=torch.int32))
    same(g.points_in_boxes(points.mlu(),src[:0].mlu()[None]),torch.full((1,6),-1,dtype=torch.int32))


def aware():
    for pooling in ("avg","max"):
        def oracle(x):
            first = (x[:2].mean(0) if pooling=="avg" else x[:2].max(0).values)
            second = first
            return torch.stack((first,second,torch.zeros_like(first))).reshape(3,1,1,1,2)
        pair(lambda x: g.roiaware(src.mlu(), points.mlu()[0,:5], x, (1,1,1), 3, pooling),
             oracle,attrs[0,:5])
    pair(lambda x: g.roiaware(src.mlu(),points.mlu()[0,:2],x,1,1,"avg"),
         lambda x: x[:0].sum().expand(3,1,1,1,2),attrs[0,:2])


def roipoint():
    b = src[None].mlu()
    pooled, empty = g.roipoint(points.mlu(), attrs.mlu(), b, 0, 5)
    cat=torch.cat((points,attrs),-1)[0]
    expected = torch.stack((cat[[0,1,2,5,0]],cat[[0,1,2,3,0]],cat.new_zeros((5,5))))[None]
    same(pooled,expected)
    same(empty,torch.tensor([[0,0,1]],dtype=torch.int32))
    try:
        g.roipoint(points.mlu(), attrs.mlu().requires_grad_(), b, 0, 5)
    except NotImplementedError:
        return
    raise AssertionError("RoIPoint should explicitly reject gradient requests")


def boundary_cases():
    source = torch.tensor([[0., 0., 0., 2., 2., 2., 0.], [0., 0., 0., 2., 2., 2., 0.],
                           [4., 0., 0., 2., 2., 2., 0.]])
    scores = torch.tensor([.7, .9, .8])
    for function in (g.nms3d, g.nms3d_normal):
        same(function(source.mlu(), scores.mlu(), 1.0)[0], torch.tensor([1, 2, 0]))
        same(function(source.mlu(), scores.mlu(), 0.5)[0], torch.tensor([1, 2]))

    query = torch.tensor([[[1.0, 0., 0.], [1.00002, 0., 0.], [0., 0., 1.], [0., 0., 1.00002]]])
    same(g.points_in_boxes(query.mlu(), source[:2].unsqueeze(0).mlu()),
         torch.tensor([[0, -1, 0, -1]], dtype=torch.int32))
    empty = source[:0].reshape(1, 0, 7)
    pooled, flags = g.roipoint(query.mlu(), query.mlu(), empty.mlu(), (0.0, 1.0, 0.0), 3)
    assert pooled.shape == (1, 0, 3, 6) and flags.shape == (1, 0)

    a = torch.tensor([[.5, 1., .2, 1.7, 2.4, 2.1, .63], [-3., 1.1, -.3, 2.1, 3.2, 1.4, -1.2]])
    b = torch.tensor([[.2, 1.7, .3, 2.1, 1.3, 1.8, -.47], [-2.1, .8, .2, 1., 2.5, 2.4, -.89]])
    from up.platform.cambricon_mlu import geometry_ops
    expected_a = a.clone().requires_grad_()
    expected_b = b.clone().requires_grad_()
    actual_a = a.mlu().requires_grad_()
    actual_b = b.mlu().requires_grad_()
    expected = geometry_ops.iou3d(expected_a, expected_b)
    actual = g.iou3d(actual_a, actual_b)
    same(actual, expected)
    expected_grad = torch.autograd.grad(expected.sum(), (expected_a, expected_b))
    actual_grad = torch.autograd.grad(actual.sum(), (actual_a, actual_b))
    for dx, reference in zip(actual_grad, expected_grad):
        same(dx, reference)


def tiled_cases():
    from up.platform.cambricon_mlu import focal_ops, geometry_ops

    positions = torch.rand(2, 333, 3) * 5 - 2.5
    boxes = torch.stack((src[:2], src[:2]), dim=0)
    device_points, device_boxes = positions.mlu(), boxes.mlu()
    expected = geometry_ops.points_in_boxes(positions, boxes)
    same(g.points_in_boxes(device_points, device_boxes), expected)
    features = torch.rand(2, 333, 7)
    reference, expected_empty = geometry_ops.roipoint(positions, features, boxes, (.1, .2, .3), 129)
    actual, actual_empty = g.roipoint(device_points, features.mlu(), device_boxes, (.1, .2, .3), 129)
    same(actual, reference)
    same(actual_empty, expected_empty)

    logits = torch.randn(110, 37)
    label = torch.arange(110, dtype=torch.int32) % 38 - 1
    table = torch.tensor([2, 3, 1, 0, 2, 2, 3, 2], dtype=torch.int32)
    for exponent in (0.0, 1.5, 2.0):
        pair(lambda x: f.softmax_focal(x, label.mlu(), norm.mlu(), exponent, .25, 37),
             lambda x: focal_ops.softmax_focal(x, label, norm, exponent, .25, 37), logits)
        pair(lambda x: f.cross_focal(x, label.mlu(), norm.mlu(), exponent, .25, 37, table.mlu(), "sum"),
             lambda x: focal_ops.cross_focal(x, label, norm, exponent, .25, 37, table, "sum"), logits)


for check in (roi_align,deform,ps_pool,ps_align,softmax,cross_focal,bev,iou,nms_rotated,nms_normal,point_query,aware,roipoint,boundary_cases,tiled_cases):
    try:
        check()
        torch.mlu.synchronize()
        print("PASS",check.__name__,flush=True)
    except Exception:
        traceback.print_exc()
        failed.append(check.__name__)
        print("FAIL",check.__name__,flush=True)
print("RESULT",len(failed),failed)
raise SystemExit(bool(failed))

