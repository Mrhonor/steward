"""Run Steward with the existing NPU texture renderer."""

import os
import runpy

from .renderer_tex.__main__ import main as _tex_main


def main() -> None:
    backend = os.environ.get("STEWARD_RENDER_BACKEND", "").strip().lower()
    if backend in ("", "auto", "npu_tex"):
        os.environ["STEWARD_RENDER_BACKEND"] = "npu_tex"
        _tex_main()
        return
    runpy.run_module("steward.cli", run_name="__main__")


if __name__ == "__main__":
    main()
