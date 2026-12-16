"""The metadata routee-compass reads: feature types and usable battery capacity."""

import json

import pytest
from pydantic import ValidationError

import routee.powertrain as pt
from routee.powertrain.core.metadata import Metadata
from routee.powertrain.core.model_config import Vehicle
from routee.powertrain.registry.entry import model_info_from_metadata
from routee.powertrain.registry.local import LocalRegistry
from routee.powertrain.registry.model_id import ModelId
from routee.powertrain.resources.bundled_registry import bundled_registry_root

BOLT = "chevrolet/bolt_bev/2017/rf_c3326385/v1"
CAMRY = "toyota/camry_ice/2016/rf_c3326385/v1"


def bundled(model_id: str) -> pt.Model:
    registry = LocalRegistry(root=bundled_registry_root(), schema_version="v2")
    return pt.load_model(model_id, registry=registry)


def test_bundled_models_carry_types_and_capacity():
    bolt, camry = bundled(BOLT).metadata, bundled(CAMRY).metadata
    for metadata in (bolt, camry):
        types = [f.type for f in metadata.contract.feature_set.features]
        assert types == ["speed", "grade"]
        assert metadata.contract.distance.type == "distance"
    assert bolt.vehicle.usable_battery_capacity_kwh == pytest.approx(55.8)
    assert camry.vehicle.usable_battery_capacity_kwh is None


def test_fields_survive_every_conversion():
    metadata = bundled(BOLT).metadata
    again = Metadata.model_validate(json.loads(metadata.model_dump_json()))
    assert again.contract == metadata.contract
    assert again.config.feature_set.features[1].type == "grade"
    capacity = metadata.vehicle.usable_battery_capacity_kwh
    assert Vehicle.from_config(again.config).usable_battery_capacity_kwh == capacity
    info = model_info_from_metadata(
        metadata.model_dump(mode="json"), ModelId.from_path(BOLT), BOLT
    )
    assert info.usable_battery_capacity_kwh == capacity


def test_untagged_columns_still_load_and_bad_values_do_not():
    assert pt.DataColumn(name="speed_mph", units="mph").type is None
    with pytest.raises(ValidationError):
        pt.DataColumn(name="speed_mph", units="mph", type="velocity")
    with pytest.raises(ValidationError):
        Vehicle(
            vehicle_description="x", powertrain_type="BEV", make="a", model="b",
            year=2020, usable_battery_capacity_kwh=0,
        )  # fmt: skip
