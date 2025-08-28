import importlib.util
import os
import subprocess
import sys
import time

import bpy

from ..utils.logger import Logger

ADDON_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


class Dependencies:
    def __init__(self):
        self.logger = Logger.setup(__name__, "DEBUG")

        self.target_libs_path = os.path.join(ADDON_ROOT, "libs")
        self.logger.debug(f"Packages Path: {self.target_libs_path}")

        self.dependencies = [
            {
                "check_name": "msgpack",
                "pip_name": "msgpack==1.1.0",
                "flags": []
            },
            {
                "check_name": "torch",
                "pip_name": "torch==2.6.0",
                "flags": ["--index-url", "https://download.pytorch.org/whl/cpu"]
            },
            {
                "check_name": "pytorch_lightning",
                "pip_name": "pytorch-lightning==2.5.1.post0",
                "flags": []
            },
            {
                "check_name": "torch_geometric",
                "pip_name": "torch-geometric==2.6.1",
                "flags": ["-f", "https://data.pyg.org/whl/torch-2.6.0+cpu.html", "--no-build-isolation"]
            },
            {
                "check_name": "torch_scatter",
                "pip_name": "torch-scatter==2.1.2",
                "flags": ["-f", "https://data.pyg.org/whl/torch-2.6.0+cpu.html", "--no-build-isolation"]
            }
        ]

        os.makedirs(self.target_libs_path, exist_ok=True)

        self.register_paths()
        self.dependencies_installed = False
        self.update_dependencies()

    def install_dependencies(self):
        bpy.ops.wm.console_toggle() # TODO: Find a way to not toggle the console if it's already open

        self.logger.info(f"Installing dependencies to: {self.target_libs_path}")
        start_time = time.time()
        self.logger.debug(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

        try:
            for dependency in self.dependencies:
                pip_name = dependency["pip_name"]
                special_flags = dependency["flags"]

                command = [
                    sys.executable, "-m", "pip", "install",
                    pip_name,
                    "--target", self.target_libs_path,
                    "--no-cache-dir"
                ]

                if special_flags:
                    command.extend(special_flags)

                self.logger.info(f"Running command: {' '.join(command)}")
                subprocess.check_call(command)
            self.logger.info("Dependencies installed successfully.")

        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to install dependencies: {e}")

        end_time = time.time()
        self.logger.debug(f"Ended at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        total_time = end_time - start_time
        total_time_str = time.strftime('%H:%M:%S', time.gmtime(total_time))
        self.logger.debug(f"Total time: {total_time_str}")

    def register_paths(self):
        self.logger.debug(f"Registering libs to: {self.target_libs_path}")
        if self.target_libs_path not in sys.path:
            sys.path.insert(0, self.target_libs_path)

    def update_dependencies(self):
        all_found = True
        for dependency in self.dependencies:
            module_name = dependency["check_name"]
            if importlib.util.find_spec(module_name) is None:
                all_found = False
                break

        if all_found:
            self.logger.debug("All dependencies found.")
            self.dependencies_installed = True
        else:
            self.logger.warning("Dependencies are not installed.")
            self.dependencies_installed = False

    def check(self):
        return self.dependencies_installed


dependencies = Dependencies()
