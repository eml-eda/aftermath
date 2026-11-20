"""Include the single, editable config tree in wheels without source duplication."""

from pathlib import Path
from shutil import copytree

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithConfigs(build_py):
    def run(self):
        super().run()
        copytree(
            Path(__file__).parent / "configs",
            Path(self.build_lib) / "aftermath_kv/resources/configs",
            dirs_exist_ok=True,
        )


setup(cmdclass={"build_py": BuildWithConfigs})
