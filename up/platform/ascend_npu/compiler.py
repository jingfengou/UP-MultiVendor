"""Private 910B2C AscendC and CANN kernels for the installed torch-npu runtime."""

import ctypes
import os
import platform
import shutil
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from up.utils.general.log_helper import default_logger as logger


def _library(source, name, compiler, suffix, flags, libraries=()):
    if not compiler:
        return None
    try:
        with TemporaryDirectory(prefix="up-ascend-") as directory:
            src = Path(directory) / (name + suffix)
            src.write_text(source, encoding="utf8")
            library = src.with_suffix(".so")
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    *flags,
                    str(src),
                    *libraries,
                    "-o",
                    str(library),
                ],
                check=True,
                cwd=directory,
                capture_output=True,
                timeout=120,
            )
            return ctypes.CDLL(str(library))
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Ascend kernel %s unavailable, using fallback: %s", name, error)
        return None


def compile_kernel(source, name, argtypes):
    """Load one typed C entry point without writing into the installed package."""
    lib = _library(
        source, name, shutil.which("bisheng"), ".asc", ["--npu-arch=dav-2201"]
    )
    if lib is None:
        return None
    _get_stream()
    launch = getattr(lib, name)
    launch.argtypes = argtypes
    launch.restype = None
    return launch


def compile_host(source, name, *, pytorch=False, opdev=False):
    """Build against the CANN toolkit and, if needed, the active PyTorch ABI."""
    home = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
    if not home:
        return None
    flags = [f"-I{home}/include"]
    libs = [f"-L{home}/lib64", "-lascendcl"]
    if opdev:
        # The standalone operator executor exports the pre-C++11 libstdc++ ABI.
        flags.extend(
            [
                "-D_GLIBCXX_USE_CXX11_ABI=0",
                f"-I{home}/include/aclnn",
                f"-I{home}/{platform.machine()}-linux/pkg_inc",
            ]
        )
        libs.extend(["-lacl_op_compiler", "-lacl_op_executor"])
    elif pytorch:
        import torch_npu

        pt = Path(torch.__file__).parent
        npu = Path(torch_npu.__file__).parent
        flags.extend(
            [
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                f"-I{pt}/include",
                f"-I{pt}/include/torch/csrc/api/include",
                f"-I{npu}/include",
                f"-I{npu}/include/third_party/acl/inc",
                f"-I{npu}/include/third_party/hccl/inc",
                f"-I{sysconfig.get_path('include')}",
            ]
        )
        libs.extend(
            [
                f"-L{pt}/lib",
                f"-L{npu}/lib",
                "-lc10",
                "-ltorch_cpu",
                "-ltorch",
                "-ltorch_npu",
            ]
        )
    libs.extend(["-lopapi", "-lnnopbase"])
    return _library(source, name, shutil.which("c++"), ".cpp", flags, libs)


@lru_cache(maxsize=1)
def _get_stream():
    lib = compile_host(
        r"""
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" void* ascend_active_stream() noexcept {
    try {
        return c10_npu::getCurrentNPUStream().stream(true);
    } catch (...) {
        return nullptr;
    }
}
""",
        "active_stream",
        pytorch=True,
    )
    if lib is None:
        return None
    fn = lib.ascend_active_stream
    fn.restype = ctypes.c_void_p
    fn.argtypes = []
    return fn


def active_stream():
    """Drain host submissions in order without waiting for device completion."""
    fn = _get_stream()
    if fn is not None:
        stream = fn()
        if stream:
            return stream
    # Older torch-npu builds may not export the queue-aware stream accessor.
    stream = torch.npu.current_stream()
    stream.synchronize()
    return stream
