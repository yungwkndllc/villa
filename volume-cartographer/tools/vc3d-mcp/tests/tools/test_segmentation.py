from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from vc3d_mcp.tools import flatten, segmentation, surface_ops

# The bridge completes a surface download within this long (SPEC.md).
BRIDGE_LIMIT_S = 15 * 60


class RemoteSurfaceTest(unittest.IsolatedAsyncioTestCase):
    async def test_waits_as_long_as_the_bridge_downloads(self):
        calls = {
            "segments.activate": (segmentation, lambda: segmentation.vc3d_activate_segment("seg")),
            "tracer.run_trace": (segmentation, lambda: segmentation.vc3d_run_trace("seg")),
            "render.tifxyz": (flatten, lambda: flatten.vc3d_render_tifxyz("seg", "zarr")),
            "flatten.slim": (flatten, lambda: flatten.vc3d_flatten_slim("seg")),
            "segment.reoptimize": (surface_ops, lambda: surface_ops.vc3d_reoptimize_segment("seg")),
            "segment.refine_alpha_comp": (surface_ops, lambda: surface_ops.vc3d_refine_segment_alpha_comp("seg")),
        }
        for method, (module, run) in calls.items():
            with self.subTest(method), patch.object(module, "_call", new_callable=AsyncMock) as call:
                call.return_value = {"jobId": "job-1"}
                self.assertEqual(await run(), {"jobId": "job-1"})
                call.assert_awaited_once()
                self.assertEqual(call.await_args.args[0], method)
                self.assertEqual(call.await_args.args[1]["segmentId"], "seg")
                self.assertGreater(call.await_args.kwargs["timeout"], BRIDGE_LIMIT_S)


if __name__ == "__main__":
    unittest.main()
