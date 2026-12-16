"""PHEV library entries: one key for a vehicle that has two mode models."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from pydantic import ValidationError

import routee.powertrain as pt
from routee.powertrain.core.metadata import Metadata
from routee.powertrain.core.phev import PhevMetadata
from routee.powertrain.io.phev import save_all_phevs_to_registry
from routee.powertrain.registry.hf import HFRegistry, build_index
from routee.powertrain.registry.local import LocalRegistry
from routee.powertrain.resources.bundled_registry import bundled_registry_root

BOLT = "chevrolet/bolt_bev/2017/rf_c3326385/v1"
PHEV_KEY = "chevrolet/volt_phev/2016/rf_c3326385"
DEPLETING = "chevrolet/volt_phev/2016/rf_charge_depleting_c3326385"
SUSTAINING = "chevrolet/volt_phev/2016/rf_charge_sustaining_c3326385"


def save_mode(root, mode, *, version=1, variant=None, capacity=13.8, factor=1.0):
    """Save the bundled Bolt model as one mode of a Volt."""
    model = pt.load_model(BOLT, registry=LocalRegistry(bundled_registry_root()))
    depleting = mode == "charge_depleting"
    vehicle = model.metadata.vehicle.model_copy(
        update={
            "model": "volt",
            "year": 2016,
            "variant": variant or mode,
            "powertrain_type": pt.PowertrainType.PHEV_EV_MODE
            if depleting
            else pt.PowertrainType.PHEV_HEV_MODE,
            "fuel_type": pt.FuelType.ELECTRICITY if depleting else pt.FuelType.GASOLINE,
            "usable_battery_capacity_kwh": capacity,
        }
    )
    model.metadata = Metadata.model_validate(
        {**dict(model.metadata), "vehicle": vehicle, "model_digest": None}
    )
    model.metadata.contract.real_world_adjustment_factor = factor
    return model.save_to_registry(root, version=version)


class TestPhevEntries(TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name)
        save_mode(self.library, "charge_depleting")
        save_mode(self.library, "charge_sustaining")

    def test_entry_points_to_both_modes(self) -> None:
        entry_id = pt.save_phev_to_registry(
            self.library, f"{DEPLETING}/v1", f"{SUSTAINING}/v1"
        )
        assert str(entry_id) == f"{PHEV_KEY}/v1"

        registry = LocalRegistry(self.library)
        entry = PhevMetadata.model_validate(registry.get_metadata(entry_id))
        assert entry.model_key == PHEV_KEY
        assert entry.vehicle.powertrain_type == pt.PowertrainType.PHEV
        assert entry.vehicle.usable_battery_capacity_kwh == 13.8
        assert entry.vehicle.variant is None
        # the modes use different fuels, so the vehicle has no single fuel type
        assert entry.vehicle.fuel_type is None
        assert entry.vehicle.mass_lbs is not None
        for mode in (entry.modes.charge_depleting, entry.modes.charge_sustaining):
            model = registry.load(mode.path)
            assert model.metadata.model_key == mode.model_key
            assert model.metadata.model_digest == mode.model_digest

    def test_saving_again_writes_only_when_a_mode_has_a_new_version(self) -> None:
        first = save_all_phevs_to_registry(self.library)
        assert [str(i) for i in first] == [f"{PHEV_KEY}/v1"]
        assert save_all_phevs_to_registry(self.library) == first

        save_mode(self.library, "charge_sustaining", version=2, factor=1.1)
        (second,) = save_all_phevs_to_registry(self.library)
        assert str(second) == f"{PHEV_KEY}/v2"
        modes = LocalRegistry(self.library).get_metadata(second)["modes"]
        assert modes["charge_depleting"]["version"] == 1
        assert modes["charge_sustaining"]["version"] == 2

    def test_mismatched_modes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a charge depleting model"):
            pt.save_phev_to_registry(
                self.library, f"{SUSTAINING}/v1", f"{DEPLETING}/v1"
            )

        save_mode(self.library, "charge_sustaining", version=2, capacity=10.0)
        with self.assertRaisesRegex(ValueError, "different battery capacities"):
            pt.save_phev_to_registry(
                self.library, f"{DEPLETING}/v1", f"{SUSTAINING}/v2"
            )

        other = save_mode(
            self.library, "charge_sustaining", variant="charge_sustaining_warmup"
        )
        with self.assertRaisesRegex(ValueError, "do not describe the same PHEV"):
            pt.save_phev_to_registry(self.library, f"{DEPLETING}/v1", other)

    def test_a_phev_with_one_mode_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            save_mode(root, "charge_depleting")
            with self.assertLogs("routee.powertrain.io.phev", "WARNING") as logs:
                assert save_all_phevs_to_registry(root) == []
        assert "only has a charge_depleting model" in logs.output[0]

    def test_search_returns_the_models_with_the_phev_key(self) -> None:
        save_all_phevs_to_registry(self.library)
        registry = LocalRegistry(self.library)
        infos = registry.query(make="chevrolet")
        assert {i.model_id.key.to_path(): i.phev_key for i in infos} == {
            DEPLETING: PHEV_KEY,
            SUSTAINING: PHEV_KEY,
        }
        assert len(registry.list_models()) == 2
        assert f"phev_key:       {PHEV_KEY}" in repr(infos[0])

    def test_loading_the_phev_key_names_the_mode_models(self) -> None:
        save_all_phevs_to_registry(self.library)
        for name in (PHEV_KEY, f"{PHEV_KEY}/v1"):
            with self.assertRaisesRegex(ValueError, "each operating mode") as e:
                pt.load_model(name, registry=LocalRegistry(self.library))
            assert f"{DEPLETING}/v1" in str(e.exception)
            assert f"{SUSTAINING}/v1" in str(e.exception)

    def test_hf_index_matches_the_local_scan(self) -> None:
        save_all_phevs_to_registry(self.library)

        library = self.library

        class LocalHub:
            def list_repo_files(self, **_):
                files = library.rglob("*.*")
                return [f.relative_to(library).as_posix() for f in files if f.is_file()]

            def hf_hub_download(self, filename, **_):
                return str(library / filename)

        with patch.object(HFRegistry, "_get_client", lambda self: LocalHub()):
            index = build_index(dry_run=True)
        local = LocalRegistry(self.library).query()
        assert index["models"] == [i.model_dump(mode="json") for i in local]
        assert json.dumps(index).count(f'"phev_key": "{PHEV_KEY}"') == 2

    def test_a_model_cannot_cover_both_modes(self) -> None:
        config = pt.load_model(
            BOLT, registry=LocalRegistry(bundled_registry_root())
        ).metadata.config
        with self.assertRaisesRegex(ValidationError, "one operating mode"):
            pt.ModelConfig.model_validate({**dict(config), "powertrain_type": "PHEV"})
