"""Build the optional Cambricon C++ and BANG C extension from the UP root."""

from pathlib import Path

from setuptools import setup
from torch_mlu.utils.cpp_extension import BuildExtension, MLUExtension


source_dir = Path(__file__).resolve().parent / "csrc"

setup(
    name="up-cambricon-mlu-native",
    ext_modules=[
        MLUExtension(
            "up.platform.cambricon_mlu._mlu_native",
            sources=[
                str(source_dir / name)
                for name in (
                    "bindings.cpp",
                    "pack.mlu",
                    "overlap.mlu",
                    "nms.mlu",
                    "focal.mlu",
                    "focal_extra.mlu",
                    "focal_extra_binding.cpp",
                    "regions.cpp",
                    "psroi.mlu",
                    "geometry.cpp",
                    "boxes.mlu",
                    "points.mlu",
                )
            ],
            libraries=["mluops", "cnnl"],
            extra_compile_args={
                "cxx": ["-O2"],
                "cncc": ["-O3", "--bang-mlu-arch=mtp_592"],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
