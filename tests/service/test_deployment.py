"""Verify how the service assigns slots from the deployment configuration."""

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
        """Allocate one slot per selected device and enable 910B2 checks."""
        cases = (
            ({}, ()),
            ({"ASCEND_VISIBLE_DEVICES": ""}, ()),
            ({"ASCEND_VISIBLE_DEVICES": "0"}, (0,)),
            ({"ASCEND_VISIBLE_DEVICES": "5"}, (5,)),
            ({"ASCEND_VISIBLE_DEVICES": "5,3"}, (5, 3)),
            ({"ASCEND_VISIBLE_DEVICES": "3,5"}, (3, 5)),
        )
        for env, devices in cases:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.ascend_devices, devices)
                self.assertEqual(
                    settings.execution_slots,
                    [("cpu", None)] * 2
                    + [("compile", None)]
                    + [("device", device) for device in devices or (None,)],
                )
                checks = {p.target for p in browser_presets(settings) if p.checks}
                self.assertEqual(checks, {"910B2"} if devices else set())

    def test_service_rejects_duplicate_physical_devices(self) -> None:
        """Reject equivalent IDs that would assign two slots to the same card."""
        with patch.dict(os.environ, {"ASCEND_VISIBLE_DEVICES": "0,00"}):
            with self.assertRaisesRegex(ValueError, "distinct"):
                Settings.from_env()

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
