import platform
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


def _compile_realm_core(src_path: Path, out_path: Path) -> None:
    system = platform.system()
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
                str(out_path),
            ]
            try:
                subprocess.run(cmd_omp, check=True)
                return
            except subprocess.CalledProcessError:
                break
        cmd = [
            compiler,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    else:
        compiler = shutil.which("g++") or shutil.which("c++") or "g++"
        cmd = [
            compiler,
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)


class BuildPyWithCore(build_py):
    def run(self) -> None:
        super().run()
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        src = Path(__file__).resolve().parent / "realm" / "csrc" / "realm_core.cpp"
        out_pkg = Path(self.build_lib) / "realm" / f"librealm_core{ext}"
        out_pkg.parent.mkdir(parents=True, exist_ok=True)
        _compile_realm_core(src, out_pkg)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(cmdclass={"build_py": BuildPyWithCore}, distclass=BinaryDistribution)
