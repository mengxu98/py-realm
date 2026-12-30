import runpy
import platform
from pathlib import Path
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


_compile_realm_core = runpy.run_path(
    str(Path(__file__).resolve().parent / "realm" / "_build.py")
)["_compile_core"]


class BuildPyWithCore(build_py):
    def run(self) -> None:
        super().run()
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        src = Path(__file__).resolve().parent / "realm" / "csrc" / "realm_core.cpp"
        out_pkg = Path(self.build_lib) / "realm" / f"librealm_fit{ext}"
        out_pkg.parent.mkdir(parents=True, exist_ok=True)
        _compile_realm_core(src, out_pkg)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(cmdclass={"build_py": BuildPyWithCore}, distclass=BinaryDistribution)
