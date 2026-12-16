from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

from routee.powertrain.core.composite import (
    Composite,
    CompositeMetadata,
    ModelReference,
    is_composite_entry,
)
from routee.powertrain.core.metadata import SCHEMA_VERSION_STRING, Metadata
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


@dataclass(frozen=True)
class CompositeType:
    """What a kind of composite entry must contain."""

    #: The powertrain type of the whole vehicle.
    powertrain_type: PowertrainType
    #: The powertrain type of each model, by the vehicle state it covers. The
    #: state must be part of the model's ``variant``.
    states: Mapping[str, PowertrainType]


COMPOSITE_TYPES: Dict[str, CompositeType] = {
    "phev": CompositeType(
        powertrain_type=PowertrainType.PHEV,
        states={
            "charge_depleting": PowertrainType.PHEV_EV_MODE,
            "charge_sustaining": PowertrainType.PHEV_HEV_MODE,
        },
    ),
}


def _covers_state(
    metadata: Metadata, state: str, powertrain_type: PowertrainType
) -> bool:
    vehicle = metadata.vehicle
    return vehicle.powertrain_type == powertrain_type and state in (
        vehicle.variant or ""
    )


def _without_state(metadata: Metadata, state: str) -> Metadata:
    """Return a copy of a model's metadata with the vehicle state left out of its
    variant, so that all models of one composite derive the same ``ModelKey``."""
    variant = (metadata.vehicle.variant or "").replace(state, "").strip("_") or None
    vehicle = metadata.vehicle.model_copy(update={"variant": variant})
    return metadata.model_copy(update={"vehicle": vehicle})


def save_composite_to_registry(
    registry_root: Union[str, Path],
    composite_type: str,
    models: Mapping[str, Union[str, ModelId]],
    vehicle_description: Optional[str] = None,
    schema_version: str = SCHEMA_VERSION_STRING,
) -> ModelId:
    """
    Add the library entry that names a vehicle and points to its models.

    The models must already be in the registry. The entry's key is theirs
    without the vehicle state: ``rf_charge_depleting_c3326385`` and
    ``rf_charge_sustaining_c3326385`` give ``rf_c3326385``.

    Args:
        registry_root: filesystem root of the local registry (the directory
            that contains the ``<schema_version>/`` subtree)
        composite_type: the kind of entry, one of ``COMPOSITE_TYPES``. For
            ``"phev"``, the states are ``charge_depleting`` and
            ``charge_sustaining``.
        models: the id of each model, with its version, by vehicle state
        vehicle_description: description of the whole vehicle. Defaults to the
            year, make and model.
        schema_version: registry schema directory name (default ``"v2"``)

    Returns: the ``ModelId`` of the entry. If a version already points to the
        same models, that version is returned and nothing is written.

    Raises:
        ValueError: if the type is unknown, the models do not cover its states,
            or they differ in vehicle, architecture, features or battery capacity
    """
    spec = COMPOSITE_TYPES.get(composite_type)
    if spec is None:
        raise ValueError(
            f"unknown composite type '{composite_type}'; expected one of "
            f"{sorted(COMPOSITE_TYPES)}"
        )
    if set(models) != set(spec.states):
        raise ValueError(
            f"a '{composite_type}' entry needs exactly one model for each of "
            f"{list(spec.states)}, got {list(models)}"
        )

    root = Path(registry_root)
    references: Dict[str, ModelReference] = {}
    metadatas: List[Metadata] = []
    for state, powertrain_type in spec.states.items():
        model_id = models[state]
        if isinstance(model_id, str):
            model_id = ModelId.from_path(model_id)
        metadata = Metadata.model_validate(
            read_directory_metadata(root / schema_version / model_id.to_path())
        )
        if not _covers_state(metadata, state, powertrain_type):
            raise ValueError(
                f"'{model_id}' is not a '{state}' model: it needs the powertrain type "
                f"'{powertrain_type.name}' and a variant that contains '{state}', but "
                f"has '{metadata.vehicle.powertrain_type.name}' and "
                f"'{metadata.vehicle.variant}'"
            )
        references[state] = ModelReference(
            model_key=model_id.key.to_path(),
            version=model_id.version,
            model_digest=metadata.model_digest,
        )
        metadatas.append(_without_state(metadata, state))

    keys = {ModelKey.from_metadata(m) for m in metadatas}
    if len(keys) > 1:
        raise ValueError(
            "the models differ in vehicle, architecture or features: without the "
            f"vehicle state, their keys are {sorted(str(k) for k in keys)}"
        )
    key = keys.pop()

    capacities = {m.vehicle.usable_battery_capacity_kwh for m in metadatas}
    if len(capacities) > 1:
        raise ValueError(
            f"the models of '{key}' have different battery capacities: {capacities} kWh"
        )

    vehicle = metadatas[0].vehicle
    # Leave out a descriptive field when the models disagree, as the two models
    # of a PHEV do on fuel type.
    differing = {
        name: None
        for name in ("mass_lbs", "fuel_type", "drivetrain", "engine", "trim")
        if any(getattr(m.vehicle, name) != getattr(vehicle, name) for m in metadatas)
    }
    entry = CompositeMetadata(
        vehicle=vehicle.model_copy(
            update={
                "vehicle_description": vehicle_description
                or f"{format_year(key.year)} {key.make} {vehicle.model}",
                "powertrain_type": spec.powertrain_type,
                **differing,
            }
        ),
        composite=Composite(type=composite_type, models=references),
        model_key=key.to_path(),
    )

    key_dir = root / schema_version / key.to_path()
    existing = _find_version(key_dir, entry.composite)
    if existing is not None:
        return ModelId.from_key(key, existing)

    entry_id = ModelId.from_key(key, _next_version(key_dir))
    target = root / schema_version / entry_id.to_path()
    target.mkdir(parents=True)
    (target / METADATA_FILENAME).write_text(
        json.dumps(entry.model_dump(mode="json"), indent=2)
    )
    return entry_id


def _find_version(key_dir: Path, composite: Composite) -> Optional[int]:
    """Return the entry version that points to these models, or ``None``."""
    if not key_dir.exists():
        return None
    for path in sorted(key_dir.iterdir()):
        match = VERSION_RE.match(path.name)
        if match is None or not (path / METADATA_FILENAME).is_file():
            continue
        metadata_dict = read_directory_metadata(path)
        if (
            is_composite_entry(metadata_dict)
            and Composite.model_validate(metadata_dict["composite"]) == composite
        ):
            return int(match.group(1))
    return None


def save_all_composites_to_registry(
    registry_root: Union[str, Path],
    schema_version: str = SCHEMA_VERSION_STRING,
) -> List[ModelId]:
    """
    Add every composite entry that the models in a local registry allow.

    Each entry points to the latest version of each model. A vehicle that lacks
    a model for one of its states is skipped with a warning.

    Args:
        registry_root: filesystem root of the local registry
        schema_version: registry schema directory name (default ``"v2"``)

    Returns: the ``ModelId`` of each entry, whether new or already present
    """
    from routee.powertrain.registry.local import LocalRegistry

    registry = LocalRegistry(registry_root, schema_version)
    metadatas = [
        (model_id, Metadata.model_validate(registry.get_metadata(model_id)))
        for model_id in registry.list_models()
    ]

    entries = []
    for composite_type, spec in COMPOSITE_TYPES.items():
        groups: Dict[ModelKey, Dict[str, Union[str, ModelId]]] = {}
        for model_id, metadata in metadatas:
            for state, powertrain_type in spec.states.items():
                if _covers_state(metadata, state, powertrain_type):
                    key = ModelKey.from_metadata(_without_state(metadata, state))
                    groups.setdefault(key, {})[state] = model_id
        for key, models in groups.items():
            missing = [state for state in spec.states if state not in models]
            if missing:
                log.warning("Skipping '%s': it has no %s model", key, missing[0])
                continue
            entries.append(
                save_composite_to_registry(
                    registry_root,
                    composite_type,
                    models,
                    schema_version=schema_version,
                )
            )
    return entries
