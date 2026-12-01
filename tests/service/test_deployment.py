"""Verify how the service selects one NPU from the deployment configuration."""

import os
import unittest
from unittest.mock import patch

from atc_service.config import Settings
from atc_service.workflows import browser_presets


class DeviceDeploymentTest(unittest.TestCase):
    """Exercise Ascend device selection from the Compose environment."""

    def test_root_execution_requires_opt_in(self) -> None:
        """Keep slot identities unless deployment explicitly enables root."""
        for env, expected in (
            ({}, False),
            ({"ATC_RUN_AS_ROOT": "0"}, False),
            ({"ATC_RUN_AS_ROOT": "1"}, True),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(Settings.from_env().run_as_root, expected)

    def test_service_enables_checks_from_selected_device(self) -> None:
        """Select the first device in configured order and enable 910B2 checks."""
        cases = (
            ({}, None),
            ({"ASCEND_VISIBLE_DEVICES": ""}, None),
            ({"ASCEND_VISIBLE_DEVICES": "0"}, 0),
            ({"ASCEND_VISIBLE_DEVICES": "5"}, 5),
            ({"ASCEND_VISIBLE_DEVICES": "5,3"}, 5),
            ({"ASCEND_VISIBLE_DEVICES": "3,5"}, 3),
        )
        for env, device in cases:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.ascend_device, device)
                checks = {p.target for p in browser_presets(settings) if p.checks}
                self.assertEqual(checks, {"910B2"} if device is not None else set())

    def test_service_rejects_invalid_device_selections(self) -> None:
        """Report an actionable error for malformed lists and invalid IDs."""
        for selection in ("5,", "5,,3", "5,-1", "2-4", "-1"):
            with (
                self.subTest(selection=selection),
                patch.dict(
                    os.environ, {"ASCEND_VISIBLE_DEVICES": selection}, clear=True
                ),
                self.assertRaisesRegex(ValueError, "comma-separated list"),
            ):
                Settings.from_env()
