"""UP 专用算子接口。平台在 native_ops.py 中绑定对应实现。"""

import importlib
from functools import lru_cache


class NativeOps:
    """各平台共用的算子签名。调用未绑定的算子时抛出 NotImplementedError。"""

    def __init__(self, platform, *, purpose="training"):
        self.platform = platform
        self.purpose = purpose

    def _missing(self, operation):
        raise NotImplementedError(
            "{} / {}: {} is not implemented".format(
                self.platform, self.purpose, operation
            )
        )

    def capabilities(self):
        """列出各算子的实现模块，implemented 表示子类是否覆盖了基类方法。"""
        return {
            name: {
                "implemented": getattr(type(self), name)
                is not getattr(NativeOps, name),
                "provider": getattr(type(self), name).__module__,
            }
            for name in NativeOps.__dict__
            if not name.startswith("_") and name != "capabilities"
        }

    def ms_deform_attn(self, value, shapes, starts, locations, weights):
        """Optional fused attention. None requests the portable grid sampler."""
        return None

    def pap_linear(self, x, curve):
        """Optional interpolation of a normalized PAP curve; None uses the task default."""
        return None

    def roi_align(
        self,
        features,
        rois,
        pooled_h,
        pooled_w,
        spatial_scale,
        sampling_ratio,
        pooled_mode,
        *,
        aligned,
    ):
        """RoIAlign 区域特征采样

        NVIDIA 参考: up/extensions/python/roi_align.py::RoIAlignFunction；内核 up/extensions/csrc/roi_align/。

        输入: features[N,C,H,W]；rois[K,5]=[batch_idx,x1,y1,x2,y2]；pooled_h/pooled_w 为输出尺寸；spatial_scale 为坐标缩放；sampling_ratio 为采样数；pooled_mode="AVG"；aligned 为原 ALIGNED_FLAG.aligned。
        输出: Tensor[K,C,pooled_h,pooled_w]；与 features 同设备、同浮点 dtype。
        反向: 对 features 求梯度；rois 和标量参数返回 None。保存 rois、特征尺寸和采样参数。
        输入按原包装转为 contiguous，rois 转成 features.dtype。空输出返回零尺寸 Tensor。原 pybind 仅导出 AVG 内核。"""
        return self._missing("roi_align")

    def psroi_align(
        self, features, rois, group_size, spatial_scale, output_dim, sampling_ratio
    ):
        """PSRoIAlign 位置敏感采样

        NVIDIA 参考: up/extensions/python/psroi_align.py::PSRoIAlignFunction；内核 up/extensions/csrc/psroi_align/。

        输入: features[N,C,H,W]；rois[K,5]；group_size、spatial_scale、output_dim、sampling_ratio。外层按通道数计算 output_dim。
        输出: Tensor[K,output_dim,group_size,group_size]，同特征设备/dtype；内部 mapping_channel 为 int32、同设备。
        反向: 只对 features 求梯度；保存 rois、mapping_channel、输入尺寸和采样参数。
        输出通道由 ROI 内的位置决定。"""
        return self._missing("psroi_align")

    def psroi_pool(self, features, rois, group_size, spatial_scale, output_dim):
        """PSRoIPool 位置敏感池化

        NVIDIA 参考: up/extensions/python/psroi_pool.py::PSRoIPoolFunction；内核 up/extensions/csrc/psroi_pooling/。

        输入: features[N,C,H,W]；rois[K,5]；group_size、spatial_scale、output_dim。
        输出: Tensor[K,output_dim,group_size,group_size]，同设备/dtype；内部 mapping_channel 为 int32。
        反向: 只对 features 求梯度；保存 rois、mapping_channel 和输入尺寸。
        池化使用离散 bin 边界和位置通道映射。"""
        return self._missing("psroi_pool")

    def deform_conv(
        self,
        input,
        offset,
        weight,
        out_channels,
        kernel_size,
        stride,
        pad,
        dilations,
        groups,
        deformable_groups,
    ):
        """DeformConv V1 可变形卷积

        NVIDIA 参考: up/extensions/python/deformable_conv.py::DeformableConvFunction；内核 up/extensions/csrc/deform_conv/。

        输入: input[N,Cin,H,W]、offset[N,2*deformable_groups*kh*kw,Hout,Wout]、weight[Cout,Cin/groups,kh,kw]；out_channels、kernel_size、stride、pad、dilations、groups、deformable_groups，二维参数沿用原 tuple。
        输出: Tensor[N,Cout,Hout,Wout]；Hout/Wout 按原 _output_size 公式；无 bias 参数。
        反向: 按 needs_input_grad 提供 input、offset、weight 三者梯度；保存必要 columns/ones 等缓冲区或厂商等效状态。
        这是 DCNv1，不是增加 modulation mask 的 DCNv2。保留参数键、采样顺序、groups 与 deformable_groups；小输入仍按原公式报错。"""
        return self._missing("deform_conv")

    def naive_nms(self, dets, thresh, *, offset):
        """UP Native NMS

        NVIDIA 参考: up/extensions/python/nms.py::_nvidia_naive_nms；内核 up/extensions/csrc/nms/。
        模型用途: 五份默认配置未用此 offset-NMS；检测连续坐标 NMS 另见 ops.py。

        输入: dets[N,5]=[x1,y1,x2,y2,score]，按调用方约定降序排列；thresh 为 IoU 阈值；offset 为原 ALIGNED_FLAG.offset（0/1）。
        输出: 保留索引 Tensor[K]，int64，返回输入 dets 所在设备。
        反向: 无梯度要求。
        重叠度严格大于阈值时抑制该框，输出索引保留输入顺序。"""
        return self._missing("naive_nms")

    def sigmoid_focal(
        self, preds, targets, weight_pos, gamma, alpha, num_classes, reduction
    ):
        """Sigmoid Focal Loss

        NVIDIA 参考: up/extensions/python/focal_loss.py::SigmoidFocalLossFunction；内核 up/extensions/csrc/focal_loss/。

        输入: preds[N,C] 为 logits；targets[N] 为 int32；背景0、前景1..C、忽略-1；weight_pos 为单元素 normalizer Tensor；gamma、alpha、num_classes=C、reduction。
        输出: reduction="none" 返回 [N,C]，其他值返回 [1] 的求和结果；原 Python 包装输出 float32。
        反向: 只对 preds 求梯度，乘上传入 grad_output；targets/weight_pos/标量无梯度。
        分母 max(weight_pos,1)。厂商显式绑定 torch_native.sigmoid_focal，训练反向由 Torch autograd 完成。"""
        return self._missing("sigmoid_focal")

    def softmax_focal(self, preds, targets, weight_pos, gamma, alpha, num_classes):
        """Softmax Focal Loss

        NVIDIA 参考: up/extensions/python/focal_loss.py::SoftmaxFocalLossFunction；内核 up/extensions/csrc/focal_loss/。

        输入: preds[N,C] logits；targets[N] int32，类别0是背景、负值忽略；weight_pos、gamma、alpha、num_classes=C。
        输出: float32 Tensor[1]，求和 loss；该接口没有 reduction 参数。
        反向: 只对 preds 求梯度；保存 softmax priors、targets、normalizer，原实现还用 [N] 缓冲区。
        先做逐行稳定 softmax；背景与前景使用不同 alpha 权重；分母 max(weight_pos,1)。不能用 Sigmoid Focal 替代。"""
        return self._missing("softmax_focal")

    def cross_focal(
        self,
        preds,
        targets,
        weight_pos,
        gamma,
        alpha,
        num_classes,
        gt_class_to_avoid,
        reduction,
    ):
        """Cross Sigmoid Focal Loss

        NVIDIA 参考: up/extensions/python/cross_focal_loss.py::CrossSigmoidFocalLossFunction；内核 up/extensions/csrc/cross_focal_loss/。

        输入: preds/targets/weight_pos/gamma/alpha/num_classes 同 Sigmoid Focal；另有 gt_class_to_avoid：int32 打包类别屏蔽表，格式按 kernel 的 neg_map 解码；保留 reduction 参数。
        输出: 原实现实际始终返回 float32 Tensor[1]：reduction 分支位于提前 return 之后，当前不可达。
        反向: 只对 preds 求梯度；保存 targets、normalizer 和屏蔽表。
        neg_map 指定参与屏蔽的负类项。"""
        return self._missing("cross_focal")

    def overlap(self, b1, b2, mode="IoU"):
        """二维框 IoU / IoF / IoS

        NVIDIA 参考: up/extensions/python/iou_overlap.py::_nvidia_gpu_iou_overlap；内核 up/extensions/csrc/iou_overlap/。
        模型用途: YOLOX GPU OTA 匹配使用；保留 +1 闭区间规则。

        输入: b1[N,>=4]、b2[M,>=4]，只取前4列 x1/y1/x2/y2；mode="IoU" / "IoF" / "IoS"。
        输出: 非空输入返回 [N,M]，同 b1 设备/dtype；任一输入为空时原接口返回 [0]，不是 [N,M]。
        反向: 原扩展没有注册几何反向。
        +1 闭区间；IoU 分母为并集，IoF 为第一组面积，IoS 为第二组面积；各分母至少1。torch_native.overlap 显式实现三种 mode。"""
        return self._missing("overlap")

    def bev_iou(self, boxes_a, boxes_b):
        """旋转框 BEV IoU

        NVIDIA 参考: up/extensions/python/iou3d_nms_utils.py::_nvidia_boxes_iou_bev；内核 up/extensions/csrc/iou3d_nms/。

        输入: boxes_a[N,7]、boxes_b[M,7]，float32；[x,y,z,dx,dy,dz,heading]，heading 为原旋转约定。
        输出: 输入设备上的 float32 Tensor[N,M]。
        反向: 原 BEV 扩展无注册反向。
        旋转方向和框中心使用原 BEV 内核的坐标约定。"""
        return self._missing("bev_iou")

    def iou3d(self, boxes_a, boxes_b):
        """三维框 IoU

        NVIDIA 参考: up/extensions/python/iou3d_nms_utils.py::_nvidia_boxes_iou3d_gpu；内核 up/extensions/csrc/iou3d_nms/。

        输入: boxes_a[N,7]、boxes_b[M,7]，float32；同 BEV 框格式。
        输出: float32 Tensor[N,M]；BEV 交集面积 × 高度交集 / max(体积并集,1e-6)。
        反向: 无完整自定义几何反向。原 BEV 缓冲区不求导，但外围高度/体积 Torch 计算可产生部分梯度；保持该图结构，不直接换成具有不同完整梯度的厂商 IoU3D。
        高度和体积由外围 PyTorch 表达式计算。"""
        return self._missing("iou3d")

    def nms3d(self, boxes, scores, thresh, pre_maxsize=None, **kwargs):
        """旋转 3D NMS

        NVIDIA 参考: up/extensions/python/iou3d_nms_utils.py::_nvidia_nms_gpu；内核 up/extensions/csrc/iou3d_nms/。

        输入: boxes[N,7] float32、scores[N]、thresh、pre_maxsize=None；**kwargs 原函数不使用。
        输出: (indices[K], None)，indices 为输入设备上的 int64；必须映射回原输入索引。
        反向: 无梯度要求。
        先按 scores 降序，再按 pre_maxsize 截断；保持旋转框重叠和排序规则，输出的 None 不能删。"""
        return self._missing("nms3d")

    def nms3d_normal(self, boxes, scores, thresh, **kwargs):
        """普通 3D NMS

        NVIDIA 参考: up/extensions/python/iou3d_nms_utils.py::_nvidia_nms_normal_gpu；内核 up/extensions/csrc/iou3d_nms/。

        输入: boxes[N,7] float32、scores[N]、thresh；**kwargs 原函数不使用。
        输出: (indices[K], None)，indices 为输入设备上的 int64。
        反向: 无梯度要求。
        按该 kernel 的轴对齐重叠规则实现，不复用旋转 NMS 的角度计算。"""
        return self._missing("nms3d_normal")

    def points_in_boxes(self, points, boxes):
        """点属于哪个三维框

        NVIDIA 参考: up/extensions/python/roiaware_pool3d_utils.py::_nvidia_points_in_boxes_gpu；内核 up/extensions/csrc/roiaware_pool3d/。

        输入: points[B,M,3]、boxes[B,T,7]，float32、contiguous，batch 数一致。
        输出: int32 Tensor[B,M]，同设备；未命中为 -1。
        反向: 无梯度要求。
        保持边界判断、旋转坐标转换、多个框命中时原 kernel 的选择顺序。"""
        return self._missing("points_in_boxes")

    def roiaware(
        self, rois, pts, pts_feature, out_size, max_pts_each_voxel, pool_method
    ):
        """RoIAwarePool3d 体素池化

        NVIDIA 参考: up/extensions/python/roiaware_pool3d_utils.py::RoIAwarePool3dFunction；内核 up/extensions/csrc/roiaware_pool3d/。

        输入: rois[N,7]、pts[P,3]、pts_feature[P,C] float32；out_size 为 int 或 (x,y,z)；max_pts_each_voxel；pool_method="max" / "avg"。
        输出: float32 Tensor[N,out_x,out_y,out_z,C]，同设备。
        反向: 只对 pts_feature 返回 [P,C] 梯度；保存 int32 点索引、argmax、pool_method 和输入尺寸。
        保留体素坐标、每体素最大点数、max/avg 的空体素与截断规则。"""
        return self._missing("roiaware")

    def roipoint(
        self, points, point_features, boxes3d, pool_extra_width, num_sampled_points=512
    ):
        """RoIPointPool3d 区域点采样

        NVIDIA 参考: up/extensions/python/roipoint_pool3d_utils.py::RoIPointPool3dFunction；内核 up/extensions/csrc/roipoint_pool3d/。

        输入: points[B,N,3]、point_features[B,N,C]、boxes3d[B,M,7] float32；pool_extra_width；num_sampled_points=512。
        输出: (pooled[B,M,S,3+C], empty_flag[B,M])；S 为采样数；pooled float32，empty_flag int32，同设备。
        反向: 原版未实现 backward。
        先按原 enlarge_box3d 扩框；保留点顺序、不足采样数时的重复策略和空框标志。"""
        return self._missing("roipoint")


_FACTORIES = {}


def register_native_ops(platform, factory, *, extension_loader=None):
    """注册算子工厂及可选的二进制加载器，支持可调用对象或 module:name。"""
    if platform in _FACTORIES:
        raise ValueError("Native factory already registered: " + platform)
    _FACTORIES[platform] = (factory, extension_loader)


def _resolve(entry):
    if isinstance(entry, str):
        module, name = entry.split(":")
        return getattr(importlib.import_module(module), name)
    return entry


def build_native_ops(runtime):
    if runtime.platform not in _FACTORIES:
        raise ValueError(f"No native ops registered for {runtime.platform}")
    factory, loader = _FACTORIES[runtime.platform]
    if loader is not None:
        load_native_extension(runtime.platform)
    return _resolve(factory)(runtime.platform, purpose=runtime.purpose)


@lru_cache(maxsize=None)
def load_native_extension(platform):
    _, loader = _FACTORIES.get(platform, (None, None))
    if loader is None:
        raise NotImplementedError(f"{platform} has no compiled UP extension binding")
    return _resolve(loader)()
