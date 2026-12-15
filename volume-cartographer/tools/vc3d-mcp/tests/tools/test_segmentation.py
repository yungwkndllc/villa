from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from vc3d_mcp.tools.segmentation import vc3d_activate_segment

# segments.activate completes a surface download within this long (SPEC.md).
BRIDGE_LIMIT_S = 15 * 60


class ActivateSegmentTest(unittest.IsolatedAsyncioTestCase):
    async def test_waits_as_long_as_the_bridge_downloads(self):
        with patch("vc3d_mcp.tools.segmentation._call", new_callable=AsyncMock) as call:
            call.return_value = {"activated": True}
            self.assertEqual(await vc3d_activate_segment("seg"), {"activated": True})
        call.assert_awaited_once()
        self.assertEqual(call.await_args.args, ("segments.activate", {"segmentId": "seg"}))
        self.assertGreater(call.await_args.kwargs["timeout"], BRIDGE_LIMIT_S)


if __name__ == "__main__":
    unittest.main()
