"""Install UP and the kernels selected by the platform environment."""

import copy
import os
import re
import subprocess
from importlib.util import find_spec
from pathlib import Path

from setuptools import find_packages, setup

build = os.getenv("UP_BUILD_PLATFORM", "auto" if os.getenv("PLATFORM") else "none")
platform = os.environ.get("PLATFORM") if build == "auto" else build

# Pure Python installs must work without importing PyTorch build tools.
if build == "cambricon_mlu":
    from torch.utils.cpp_extension import BuildExtension, CppExtension
elif platform in ("nvidia", "metax_cuda"):
    from torch import _utils_internal
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension


def requirements(name):
    lines = Path("requirements", name).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def extensions():
    if not platform:
        raise ValueError(
            "Set PLATFORM to the runtime platform name before installing UP"
        )
    if platform == "none":
        return [], {}
    # The prefix optimization depends on the CPU shuffle used in this MLU
    # runtime. Keep the existing pure-Python wheel for automatic builds.
    if build == "cambricon_mlu":
        module = CppExtension(
            "up.platform.cambricon_mlu._sampling",
            ["up/platform/cambricon_mlu/sampling.cpp"],
            extra_compile_args=["-O3"],
        )
        modules = [module]
        mlu = find_spec("torch_mlu")
        sdk = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
        if mlu is not None and (sdk / "include/cnnl.h").is_file():
            root = Path(mlu.origin).parent / "csrc"
            modules.append(
                CppExtension(
                    "up.platform.cambricon_mlu._batch",
                    ["up/platform/cambricon_mlu/batch.cpp"],
                    include_dirs=[str(root / "include"), str(sdk / "include")],
                    library_dirs=[str(root / "lib"), str(sdk / "lib64")],
                    libraries=["torch_mlu", "cnnl"],
                    extra_compile_args=["-O2", "-g0"],
                )
            )
            modules.append(
                CppExtension(
                    "up.platform.cambricon_mlu._bn",
                    ["up/platform/cambricon_mlu/bn.cpp"],
                    include_dirs=[str(root / "include"), str(sdk / "include")],
                    library_dirs=[str(root / "lib"), str(sdk / "lib64")],
                    libraries=["torch_mlu", "cnnl"],
                    extra_compile_args=["-O2", "-g0"],
                )
            )
            if (sdk / "include/mlu_op.h").is_file() and (
                sdk / "lib64/libmluops.so"
            ).exists():
                modules.append(
                    CppExtension(
                        "up.platform.cambricon_mlu._rpn",
                        ["up/platform/cambricon_mlu/rpn.cpp"],
                        include_dirs=[str(root / "include"), str(sdk / "include")],
                        library_dirs=[str(root / "lib"), str(sdk / "lib64")],
                        libraries=["torch_mlu", "mluops"],
                        extra_compile_args=["-O2", "-g0"],
                    )
                )
            if (sdk / "bin/cncc").is_file() and (sdk / "include/cnrt.h").is_file():
                for op in ("pap_rank", "roi_align"):
                    modules.append(
                        CppExtension(
                            f"up.platform.cambricon_mlu._{op}",
                            [f"up/platform/cambricon_mlu/{op}.cpp"],
                            depends=[f"up/platform/cambricon_mlu/{op}.mlu"],
                            include_dirs=[str(root / "include"), str(sdk / "include")],
                            library_dirs=[str(root / "lib"), str(sdk / "lib64")],
                            libraries=["torch_mlu", "cnrt"],
                            extra_compile_args=["-O2", "-g0"],
                        )
                    )

        class CambriconBuildExtension(BuildExtension):
            def build_extension(self, extension):
                if extension.name.endswith(("._pap_rank", "._roi_align")):
                    source = extension.depends[0]
                    obj = Path(self.build_temp) / (Path(source).stem + "_mlu.o")
                    obj.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            str(sdk / "bin/cncc"),
                            "-O3",
                            "-fPIC",
                            "--bang-mlu-arch=mtp_592",
                            "-c",
                            source,
                            "-o",
                            str(obj),
                        ],
                        check=True,
                    )
                    extension.extra_objects = [str(obj)]
                return super().build_extension(extension)

        return modules, {"build_ext": CambriconBuildExtension}
    if platform not in ("nvidia", "metax_cuda"):
        if build == "auto":
            return [], {}  # The vendor SDK or plugin supplies this platform's ops.
        raise ValueError(
            "UP_BUILD_PLATFORM accepts auto, none, nvidia, metax_cuda or cambricon_mlu"
        )
    is_maca = bool(getattr(_utils_internal, "USE_MACA", False))
    if is_maca != (platform == "metax_cuda"):
        raise RuntimeError(
            "UP_BUILD_PLATFORM={} does not match the installed PyTorch vendor".format(
                platform
            )
        )
    if CUDA_HOME is None:
        raise RuntimeError(
            "Native build needs the matching vendor PyTorch and CUDA toolkit / MACA cuBridge"
        )
    if platform == "metax_cuda":
        if not (Path(CUDA_HOME) / "bin" / "cucc").is_file():
            raise RuntimeError("MetaX build needs MACA cuBridge (CUDA_HOME/bin/cucc)")
        # cuBridge uses this CUDA compatibility macro, not an NVIDIA device.
        # Specifying it also avoids probing active GPUs during a CPU-only build.
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
    source = Path("up/extensions/csrc")
    files = sorted(
        str(p) for pattern in ("*.cpp", "*.cu") for p in source.rglob(pattern)
    )
    module_name = (
        "up.extensions._C" if platform == "nvidia" else "up.platform.metax_cuda._C"
    )
    module = CUDAExtension(
        module_name,
        files,
        include_dirs=[str(source.resolve())],
        define_macros=[("WITH_CUDA", None)],
        extra_compile_args={
            "cxx": [],
            "nvcc": [
                "-DCUDA_HAS_FP16=1",
                "-D__CUDA_NO_HALF_OPERATORS__",
                "-D__CUDA_NO_HALF_CONVERSIONS__",
                "-D__CUDA_NO_HALF2_OPERATORS__",
            ],
        },
    )

    class VendorBuildExtension(BuildExtension):
        def finalize_options(self):
            super().finalize_options()
            # Never reuse another vendor's object files when building in one checkout.
            self.build_temp = str(Path(self.build_temp) / platform)
            if platform == "metax_cuda":
                # Non-root containers may have HOME=/; cuBridge needs writable scratch.
                scratch = Path(self.build_temp).resolve() / "cubridge"
                scratch.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("CUBRIDGE_HOME", str(scratch))

        def build_extension(self, extension):
            if platform != "metax_cuda" or extension is not module:
                return super().build_extension(extension)
            compile_sources = self.compiler.compile
            unfused_sources = {
                (source / "roi_align" / "roi_align_kernel.cu").resolve(),
                (source / "nms" / "continuous_nms.cu").resolve(),
            }

            def compile_with_roi_flags(
                sources,
                output_dir=None,
                macros=None,
                include_dirs=None,
                debug=0,
                extra_preargs=None,
                extra_postargs=None,
                depends=None,
            ):
                # RoIAlign keeps its validated rounding; NMS must retain the old
                # Torch IoU arithmetic at threshold boundaries.
                # Separate object directories also keep Ninja's flag caches isolated.
                roi = [p for p in sources if Path(p).resolve() in unfused_sources]
                others = [
                    p for p in sources if Path(p).resolve() not in unfused_sources
                ]
                objects = []
                for group, is_roi in ((others, False), (roi, True)):
                    if not group:
                        continue
                    flags = copy.deepcopy(extra_postargs)
                    directory = output_dir
                    if is_roi:
                        flags["nvcc"].append("--fmad=false")
                        flags["nvcc"].append("-DUP_METAX_ROI_NHWC")
                        directory = str(Path(output_dir) / "roi_align_fmad_off")
                    objects.extend(
                        compile_sources(
                            group,
                            output_dir=directory,
                            macros=macros,
                            include_dirs=include_dirs,
                            debug=debug,
                            extra_preargs=extra_preargs,
                            extra_postargs=flags,
                            depends=depends,
                        )
                    )
                return objects

            # BuildExtension has already configured the vendor compiler at this point.
            self.compiler.compile = compile_with_roi_flags
            try:
                return super().build_extension(extension)
            finally:
                self.compiler.compile = compile_sources

    modules = [module]
    if platform == "metax_cuda":
        kernels = Path("up/platform/metax_cuda/csrc")
        modules.append(
            CUDAExtension(
                "up.platform.metax_cuda._fusion",
                sorted(
                    str(p) for p in kernels.iterdir() if p.suffix in {".cpp", ".cu"}
                ),
                include_dirs=[str(kernels.resolve())],
                extra_compile_args={"cxx": [], "nvcc": ["-O3", "--fmad=false"]},
            )
        )
        modules.append(
            CUDAExtension(
                "up.platform.metax_cuda._fpn",
                [
                    "up/platform/metax_cuda/fpn.cpp",
                    "up/platform/metax_cuda/winograd.cu",
                ],
                extra_compile_args={
                    "cxx": ["-O2", "-g0"],
                    "nvcc": ["-O3", "-std=c++17"],
                },
            )
        )
        modules.append(
            CUDAExtension(
                "up.platform.metax_cuda._pap_rank",
                ["up/platform/metax_cuda/pap_rank.cu"],
                extra_compile_args={
                    "cxx": ["-O2", "-g0"],
                    "nvcc": ["-O3", "-std=c++17"],
                },
            )
        )
    return modules, {"build_ext": VendorBuildExtension}


ext_modules, cmdclass = extensions()
version = re.search(
    r'__version__ = "(.*?)"', Path("up/__init__.py").read_text(encoding="utf-8")
).group(1)
setup(
    name="UP",
    version=version,
    packages=find_packages() + ["up.configs"],
    package_dir={"up.configs": "configs"},
    install_requires=requirements("runtime.txt") + requirements("yolo26.txt"),
    python_requires=">=3.10",
    description="UP with config-selected accelerator runtimes and official model plugins",
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    include_package_data=True,
    package_data={
        "up.tasks.det.plugins.detr.official": ["LICENSE"],
        "up.configs": [
            "quickstart/models.yaml",
            "cls/*/*.yaml",
            "det/*/*.yaml",
            "det/*/*.json",
        ],
    },
    extras_require={
        "yolo11": ["ultralytics==8.3.225"],
        "onnx": ["onnx>=1.16,<2", "onnxruntime>=1.18,<2"],
    },
)
