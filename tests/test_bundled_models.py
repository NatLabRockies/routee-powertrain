import unittest

import pandas as pd

from routee.powertrain.registry.local import LocalRegistry
from routee.powertrain.resources.bundled_registry import bundled_registry_root


class TestBundledModels(unittest.TestCase):
    """The models that ship with the package give sensible answers."""

    def setUp(self):
        registry = LocalRegistry(root=bundled_registry_root(), schema_version="v2")
        self.models = {str(i): registry.load(i) for i in registry.list_models()}
        self.assertGreater(len(self.models), 0)

    def _rates(self, model, distance=0.2):
        """Energy per mile at 65 mph on a -4%, flat and +4% link."""
        frame = pd.DataFrame(
            {"speed_mph": 65.0, "grade_percent": [-4.0, 0.0, 4.0], "distance": distance}
        )
        return (model.predict(frame).iloc[:, 0] / distance).tolist()

    def test_a_climb_costs_clearly_more_than_flat_ground(self):
        # The library published in August 2026 was trained on simulations that
        # lost road grade, and its gasoline models priced a 4% climb the same
        # as flat road. Lifting the vehicle alone adds well over half again.
        for key, model in self.models.items():
            with self.subTest(model=key):
                down, flat, up = self._rates(model)
                self.assertLess(down, flat)
                self.assertGreater(up, 1.5 * flat)

    def test_energy_per_mile_does_not_depend_on_link_length(self):
        # A router prices links of any length, well past the training range.
        for key, model in self.models.items():
            with self.subTest(model=key):
                for short, long in zip(self._rates(model), self._rates(model, 10.0)):
                    self.assertAlmostEqual(short, long, places=6)


if __name__ == "__main__":
    unittest.main()
