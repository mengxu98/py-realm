import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from importlib.metadata import distribution


def _eigen():
    override = os.environ.get("REALM_EIGEN_INCLUDE")
    if override:
        path = Path(override)
    else:
        path = Path(
            distribution("cmeel-eigen").locate_file("cmeel.prefix/include/eigen3")
        )
    if not (path / "Eigen/Dense").is_file():
        raise RuntimeError(
            "Eigen headers not found. Set REALM_EIGEN_INCLUDE to the Eigen include directory."
        )
    return str(path)


def _compile_core(src_path: Path, lib_path: Path) -> None:
    system = platform.system()
    tmp_path = lib_path.with_name(f".{lib_path.name}.{os.getpid()}.tmp")
    if system == "Darwin":
        compiler = shutil.which("clang++") or "c++"
        omp_candidates = []
        py_lib = Path(sys.prefix, "lib", "libomp.dylib")
        if py_lib.is_file():
            inc_dir = None
            for inc_try in (
                Path(sys.prefix, "include"),
                Path("/opt/homebrew/opt/libomp/include"),
                Path("/usr/local/opt/libomp/include"),
            ):
                if (inc_try / "omp.h").is_file():
                    inc_dir = inc_try
                    break
            if inc_dir is not None:
                omp_candidates.append((inc_dir, Path(sys.prefix, "lib")))
        else:
            for omp_prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                if (
                    Path(omp_prefix, "lib", "libomp.dylib").is_file()
                    and Path(omp_prefix, "include", "omp.h").is_file()
                ):
                    omp_candidates.append(
                        (Path(omp_prefix, "include"), Path(omp_prefix, "lib"))
                    )
        for inc_dir, lib_dir in omp_candidates:
            cmd_omp = [
                compiler,
                "-O3",
                "-ffp-contract=off",
                "-I" + _eigen(),
                "-std=c++17",
                "-Xpreprocessor",
                "-fopenmp",
                f"-I{inc_dir}",
                f"-L{lib_dir}",
                "-lomp",
                f"-Wl,-rpath,{lib_dir}",
                "-shared",
                "-fPIC",
                str(src_path),
                "-o",
                str(tmp_path),
            ]
            try:
                subprocess.run(cmd_omp, check=True)
                os.replace(tmp_path, lib_path)
                return
            except subprocess.CalledProcessError:
                tmp_path.unlink(missing_ok=True)
                break
        reason = (
            "OpenMP compilation failed" if omp_candidates else "OpenMP was not found"
        )
        warnings.warn(
            f"{reason}. Building the serial solver", RuntimeWarning, stacklevel=2
        )
        cmd = [
            compiler,
            "-O3",
            "-ffp-contract=off",
            "-I" + _eigen(),
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)
    else:
        compiler = shutil.which("g++") or shutil.which("c++") or "g++"
        cmd = [
            compiler,
            "-O3",
            "-ffp-contract=off",
            "-I" + _eigen(),
            "-std=c++17",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)
