"""Composite library entries: one key for a vehicle that has several models."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import routee.powertrain as pt
from routee.powertrain.core.metadata import Metadata
from routee.powertrain.core.composite import CompositeMetadata
from routee.powertrain.io.composite import save_all_composites_to_registry
from routee.powertrain.registry.hf import HFRegistry, build_index
from routee.powertrain.registry.local import LocalRegistry
from routee.powertrain.resources.bundled_registry import bundled_registry_root
from routee.powertrain.trainers.sklearn_random_forest import (
    SklearnRandomForestTrainer,
)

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


class TestCompositeEntries(TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name)
        save_mode(self.library, "charge_depleting")
        save_mode(self.library, "charge_sustaining")

    def save_phev(self, depleting, sustaining):
        return pt.save_composite_to_registry(
            self.library,
            "phev",
            {"charge_depleting": depleting, "charge_sustaining": sustaining},
        )

    def test_entry_points_to_both_modes(self) -> None:
        entry_id = self.save_phev(f"{DEPLETING}/v1", f"{SUSTAINING}/v1")
        assert str(entry_id) == f"{PHEV_KEY}/v1"

        registry = LocalRegistry(self.library)
        entry = CompositeMetadata.model_validate(registry.get_metadata(entry_id))
        assert entry.model_key == PHEV_KEY
        assert entry.vehicle.powertrain_type == pt.PowertrainType.PHEV
        assert entry.vehicle.usable_battery_capacity_kwh == 13.8
        assert entry.vehicle.variant is None
        # the modes use different fuels, so the vehicle has no single fuel type
        assert entry.vehicle.fuel_type is None
        assert entry.vehicle.mass_lbs is not None
        assert entry.composite.type == "phev"
        assert set(entry.composite.models) == {"charge_depleting", "charge_sustaining"}
        for reference in entry.composite.models.values():
            model = registry.load(reference.path)
            assert model.metadata.model_key == reference.model_key
            assert model.metadata.model_digest == reference.model_digest

    def test_saving_again_writes_only_when_a_mode_has_a_new_version(self) -> None:
        first = save_all_composites_to_registry(self.library)
        assert [str(i) for i in first] == [f"{PHEV_KEY}/v1"]
        assert save_all_composites_to_registry(self.library) == first

        save_mode(self.library, "charge_sustaining", version=2, factor=1.1)
        (second,) = save_all_composites_to_registry(self.library)
        assert str(second) == f"{PHEV_KEY}/v2"
        modes = LocalRegistry(self.library).get_metadata(second)["composite"]["models"]
        assert modes["charge_depleting"]["version"] == 1
        assert modes["charge_sustaining"]["version"] == 2

    def test_mismatched_models_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a 'charge_depleting' model"):
            self.save_phev(f"{SUSTAINING}/v1", f"{DEPLETING}/v1")

        save_mode(self.library, "charge_sustaining", version=2, capacity=10.0)
        with self.assertRaisesRegex(ValueError, "different battery capacities"):
            self.save_phev(f"{DEPLETING}/v1", f"{SUSTAINING}/v2")

        other = save_mode(
            self.library, "charge_sustaining", variant="charge_sustaining_warmup"
        )
        with self.assertRaisesRegex(ValueError, "differ in vehicle, architecture"):
            self.save_phev(f"{DEPLETING}/v1", other)

    def test_type_and_states_must_be_known(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown composite type 'thermal'"):
            pt.save_composite_to_registry(self.library, "thermal", {})
        with self.assertRaisesRegex(ValueError, "exactly one model for each"):
            pt.save_composite_to_registry(
                self.library, "phev", {"charge_depleting": f"{DEPLETING}/v1"}
            )

    def test_an_entry_of_a_newer_type_can_be_read(self) -> None:
        entry_id = self.save_phev(f"{DEPLETING}/v1", f"{SUSTAINING}/v1")
        path = self.library / "v2" / entry_id.to_path() / "metadata.json"
        path.write_text(path.read_text().replace('"type": "phev"', '"type": "new"'))
        infos = LocalRegistry(self.library).query()
        assert [i.composite_key for i in infos] == [PHEV_KEY, PHEV_KEY]

    def test_a_phev_with_one_mode_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            save_mode(root, "charge_depleting")
            with self.assertLogs("routee.powertrain.io.composite", "WARNING") as logs:
                assert save_all_composites_to_registry(root) == []
        assert "it has no charge_sustaining model" in logs.output[0]

    def test_search_returns_the_models_with_the_composite_key(self) -> None:
        save_all_composites_to_registry(self.library)
        registry = LocalRegistry(self.library)
        infos = registry.query(make="chevrolet")
        assert {i.model_id.key.to_path(): i.composite_key for i in infos} == {
            DEPLETING: PHEV_KEY,
            SUSTAINING: PHEV_KEY,
        }
        assert len(registry.list_models()) == 2
        assert f"composite_key:  {PHEV_KEY}" in repr(infos[0])

    def test_loading_the_composite_key_names_its_models(self) -> None:
        save_all_composites_to_registry(self.library)
        for name in (PHEV_KEY, f"{PHEV_KEY}/v1"):
            with self.assertRaisesRegex(
                ValueError, "separate model for each of its states"
            ) as e:
                pt.load_model(name, registry=LocalRegistry(self.library))
            assert f"{DEPLETING}/v1" in str(e.exception)
            assert f"{SUSTAINING}/v1" in str(e.exception)

    def test_hf_index_matches_the_local_scan(self) -> None:
        save_all_composites_to_registry(self.library)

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
        assert json.dumps(index).count(f'"composite_key": "{PHEV_KEY}"') == 2

    def test_a_single_model_can_cover_the_whole_phev(self) -> None:
        """One model may predict both fuels, with the state of charge as an input."""
        save_all_composites_to_registry(self.library)
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            rng.random((200, 5)), columns=["mph", "soc", "miles", "kwh", "gge"]
        )
        config = pt.ModelConfig(
            vehicle_description="Volt",
            powertrain_type=pt.PowertrainType.PHEV,
            make="chevrolet",
            model="volt",
            year=2016,
            feature_set=pt.FeatureSet(
                features=[
                    pt.DataColumn(name="mph", units="mph", type="speed"),
                    pt.DataColumn(name="soc", units="percent", type="custom"),
                ]
            ),
            distance=pt.DataColumn(name="miles", units="miles"),
            target=pt.TargetSet(
                targets=[
                    pt.DataColumn(name="kwh", units="kilowatt-hour"),
                    pt.DataColumn(name="gge", units="gallons gasoline"),
                ]
            ),
        )
        model_id = (
            SklearnRandomForestTrainer()
            .train(df, config)
            .save_to_registry(self.library)
        )
        assert model_id.vehicle_slug == "volt_phev"

        registry = LocalRegistry(self.library)
        model = pt.load_model(model_id.key.to_path(), registry=registry)
        assert list(model.predict(df).columns) == ["kwh", "gge"]
        (info,) = registry.query(powertrain_type="PHEV", fuzzy=False)
        assert info.model_id == model_id
        assert info.composite_key is None
