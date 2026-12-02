import torch
from up.runtime import setup_runtime
from up.platform.ops import nms, box_overlap
from up.tasks.det.models.utils.nms_wrapper import nms as recipe_nms

runtime=setup_runtime({'runtime':{'platform':'cambricon_mlu'}})
runtime.set_device(0)
device=runtime.device
runtime.configure_dnn({'deterministic':False,'allow_tf32':False})
assert not torch.backends.cnnl.deterministic
assert not torch.backends.cnnl.allow_tf32
assert not torch.backends.mlu.matmul.allow_tf32
print('CNNL benchmark: SDK unsupported; deterministic=False; CNNL and matmul TF32=False')
a=torch.tensor([[0.,0.,3.,3.]],device=device)
b=torch.tensor([[2.,2.,4.,4.]],device=device)
for mode,value in [('IoU',4/21),('IoF',4/16),('IoS',4/9)]:
 out=box_overlap(a,b,mode)
 assert out.device==device and out.dtype==a.dtype
 torch.testing.assert_close(out.cpu(),torch.tensor([[value]]),rtol=1e-4,atol=1e-5)
assert box_overlap(a[:0],b).shape==(0,)
boxes=torch.tensor([[0.,0.,10.,10.],[0.,0.,10.,10.],[20.,20.,30.,30.]],device=device)
scores=torch.tensor([.9,.8,.7],device=device)
for threshold,want in [(.65,[0,2]),(1.,[0,1,2])]:
 keep=nms(boxes,scores,threshold)
 assert keep.device==device and keep.dtype==torch.int64 and keep.tolist()==want
empty=nms(boxes[:0],scores[:0],.65)
assert empty.device==device and empty.dtype==torch.int64 and empty.numel()==0
_,keep=recipe_nms(torch.cat([boxes,scores[:,None]],1),{'type':'naive','nms_iou_thresh':.65})
assert keep.device==device and keep.dtype==torch.int64 and keep.tolist()==[0,2]
print('PASS: OTA overlap IoU/IoF/IoS, empty input, continuous NMS and recipe NMS with device indices')
