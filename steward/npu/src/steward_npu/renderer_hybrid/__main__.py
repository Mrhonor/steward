"""Run the unchanged Steward command line with the NPU hybrid 3DGS renderer installed.

usage: STEWARD_RENDER_BACKEND=npu_hybrid NPU_DEVICE=<card> python -m steward_npu.renderer_hybrid <steward args>
"""

import os
import runpy


def main() -> None:
    os.environ.setdefault("STEWARD_RENDER_BACKEND", "npu_hybrid")
    from .hybrid_renderer import install

    install()
    runpy.run_module("steward.cli", run_name="__main__")


if __name__ == "__main__":
    main()
