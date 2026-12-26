"""Build small AscendC operators privately during 910B2C model preparation."""

import ctypes
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from up.utils.general.log_helper import default_logger as logger


def compile_kernel(source, name, argtypes):
    """Load one typed C entry point without writing into the installed package."""
    compiler = shutil.which("bisheng")
    if compiler is None:
        return None
    try:
        with TemporaryDirectory(prefix="up-ascend-") as directory:
            src = Path(directory) / f"{name}.asc"
            src.write_text(source, encoding="utf8")
            library = src.with_suffix(".so")
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    "--npu-arch=dav-2201",
                    str(src),
                    "-o",
                    str(library),
                ],
                check=True,
                cwd=directory,
                capture_output=True,
                timeout=120,
            )
            launch = getattr(ctypes.CDLL(str(library)), name)
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("AscendC %s unavailable, using eager fallback: %s", name, error)
        return None
    launch.argtypes = argtypes
    launch.restype = None
    return launch
