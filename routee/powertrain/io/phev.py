from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

from routee.powertrain.core.metadata import SCHEMA_VERSION_STRING, Metadata
from routee.powertrain.core.phev import (
    PhevMetadata,
    PhevModeModel,
    PhevModes,
    is_phev_entry,
)
from routee.powertrain.core.powertrain_type import PowertrainType
from routee.powertrain.core.year import format_year
from routee.powertrain.io.archive import (
    METADATA_FILENAME,
    _next_version,
    read_directory_metadata,
)
from routee.powertrain.registry.entry import VERSION_RE
from routee.powertrain.registry.model_id import ModelId, ModelKey

log = logging.getLogger(__name__)

_MODE_NAMES = {
    PowertrainType.PHEV_EV_MODE: "charge_depleting",
    PowertrainType.PHEV_HEV_MODE: "charge_sustaining",
}


def _without_mode(metadata: Metadata) -> Metadata:
    """Return a copy of a mode model's metadata with the mode left out of its
    variant, so that both modes of a PHEV derive the same ``ModelKey``."""
    vehicle = metadata.vehicle
    mode = _MODE_NAMES.get(vehicle.powertrain_type)
    if mode is None:
        raise ValueError(
            f"'{metadata.derived_model_key}' is not a PHEV mode model; its powertrain "
            f"type is '{vehicle.powertrain_type.name}'"
        )
    if vehicle.variant is None or mode not in vehicle.variant:
        raise ValueError(
            f"the variant of '{metadata.derived_model_key}' must name its operating "
            f"mode, '{mode}'"
        )
    variant = vehicle.variant.replace(mode, "").strip("_") or None
    return metadata.model_copy(
        update={"vehicle": vehicle.model_copy(update={"variant": variant})}
    )


def _read_mode(
    registry_root: Path, schema_version: str, model_id: ModelId, mode: str
) -> Metadata:
    directory = registry_root / schema_version / model_id.to_path()
    metadata = Metadata.model_validate(read_directory_metadata(directory))
    if _MODE_NAMES.get(metadata.vehicle.powertrain_type) != mode:
        raise ValueError(
            f"'{model_id}' is not a {mode.replace('_', ' ')} model; its powertrain "
            f"type is '{metadata.vehicle.powertrain_type.name}'"
        )
    return metadata


def save_phev_to_registry(
    registry_root: Union[str, Path],
    charge_depleting: Union[str, ModelId],
    charge_sustaining: Union[str, ModelId],
    vehicle_description: Optional[str] = None,
    schema_version: str = SCHEMA_VERSION_STRING,
) -> ModelId:
    """
    Add the library entry that names a PHEV and points to its two mode models.

    Both models must already be in the registry. The entry's key is theirs
    without the operating mode: ``rf_charge_depleting_c3326385`` and
    ``rf_charge_sustaining_c3326385`` give ``rf_c3326385``.

    Args:
        registry_root: filesystem root of the local registry (the directory
            that contains the ``<schema_version>/`` subtree)
        charge_depleting: id of the charge depleting model, with its version
        charge_sustaining: id of the charge sustaining model, with its version
        vehicle_description: description of the whole vehicle. Defaults to the
            year, make and model.
        schema_version: registry schema directory name (default ``"v2"``)

    Returns: the ``ModelId`` of the entry. If a version already points to the
        same two models, that version is returned and nothing is written.

    Raises:
        ValueError: if the models are not the two modes of one PHEV, or differ
            in architecture, features or battery capacity
    """
    root = Path(registry_root)
    if isinstance(charge_depleting, str):
        charge_depleting = ModelId.from_path(charge_depleting)
    if isinstance(charge_sustaining, str):
        charge_sustaining = ModelId.from_path(charge_sustaining)

    depleting = _read_mode(root, schema_version, charge_depleting, "charge_depleting")
    sustaining = _read_mode(
        root, schema_version, charge_sustaining, "charge_sustaining"
    )

    key = ModelKey.from_metadata(_without_mode(depleting))
    sustaining_key = ModelKey.from_metadata(_without_mode(sustaining))
    if key != sustaining_key:
        raise ValueError(
            "the two models do not describe the same PHEV, architecture and features: "
            f"without the mode, their keys are '{key}' and '{sustaining_key}'"
        )

    capacity = depleting.vehicle.usable_battery_capacity_kwh
    if capacity != sustaining.vehicle.usable_battery_capacity_kwh:
        raise ValueError(
            f"the two models of '{key}' have different battery capacities: "
            f"{capacity} and {sustaining.vehicle.usable_battery_capacity_kwh} kWh"
        )

    # Leave out a descriptive field when the modes disagree, as they do on fuel type.
    differing = {
        name: None
        for name in ("mass_lbs", "fuel_type", "drivetrain", "engine", "trim")
        if getattr(depleting.vehicle, name) != getattr(sustaining.vehicle, name)
    }
    description = vehicle_description or (
        f"{format_year(key.year)} {key.make} {depleting.vehicle.model} plug-in hybrid"
    )
    modes = PhevModes(
        charge_depleting=PhevModeModel(
            model_key=charge_depleting.key.to_path(),
            version=charge_depleting.version,
            model_digest=depleting.model_digest,
        ),
        charge_sustaining=PhevModeModel(
            model_key=charge_sustaining.key.to_path(),
            version=charge_sustaining.version,
            model_digest=sustaining.model_digest,
        ),
    )
    entry = PhevMetadata(
        vehicle=_without_mode(depleting).vehicle.model_copy(
            update={
                "vehicle_description": description,
                "powertrain_type": PowertrainType.PHEV,
                **differing,
            }
        ),
        modes=modes,
        model_key=key.to_path(),
    )

    key_dir = root / schema_version / key.to_path()
    existing = _find_version_by_modes(key_dir, modes)
    if existing is not None:
        return ModelId.from_key(key, existing)

    model_id = ModelId.from_key(key, _next_version(key_dir))
    target = root / schema_version / model_id.to_path()
    target.mkdir(parents=True)
    (target / METADATA_FILENAME).write_text(
        json.dumps(entry.model_dump(mode="json"), indent=2)
    )
    return model_id


def _find_version_by_modes(key_dir: Path, modes: PhevModes) -> Optional[int]:
    """Return the entry version that points to these two models, or ``None``."""
    if not key_dir.exists():
        return None
    for path in sorted(key_dir.iterdir()):
        match = VERSION_RE.match(path.name)
        if match is None or not (path / METADATA_FILENAME).is_file():
            continue
        metadata_dict = read_directory_metadata(path)
        if (
            is_phev_entry(metadata_dict)
            and PhevMetadata.model_validate(metadata_dict).modes == modes
        ):
            return int(match.group(1))
    return None


def save_all_phevs_to_registry(
    registry_root: Union[str, Path],
    schema_version: str = SCHEMA_VERSION_STRING,
) -> List[ModelId]:
    """
    Add an entry for every PHEV in a local registry that has both mode models.

    Each entry points to the latest version of each model. A PHEV with only one
    mode is skipped with a warning.

    Args:
        registry_root: filesystem root of the local registry
        schema_version: registry schema directory name (default ``"v2"``)

    Returns: the ``ModelId`` of each entry, whether new or already present
    """
    from routee.powertrain.registry.local import LocalRegistry

    registry = LocalRegistry(registry_root, schema_version)
    pairs: Dict[ModelKey, Dict[str, ModelId]] = {}
    for model_id in registry.list_models():
        metadata_dict = registry.get_metadata(model_id)
        mode = _MODE_NAMES.get(
            PowertrainType.from_string(metadata_dict["vehicle"]["powertrain_type"])
        )
        if mode is None:
            continue
        key = ModelKey.from_metadata(
            _without_mode(Metadata.model_validate(metadata_dict))
        )
        pairs.setdefault(key, {})[mode] = model_id

    entries = []
    for key, modes in pairs.items():
        if len(modes) < 2:
            log.warning("Skipping PHEV '%s': it only has a %s model", key, *modes)
            continue
        entries.append(
            save_phev_to_registry(
                registry_root,
                charge_depleting=modes["charge_depleting"],
                charge_sustaining=modes["charge_sustaining"],
                schema_version=schema_version,
            )
        )
    return entries
