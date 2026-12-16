from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator

from routee.powertrain.core.metadata import SCHEMA_VERSION
from routee.powertrain.core.model_config import Vehicle
from routee.powertrain.core.powertrain_type import PowertrainType


class PhevModeModel(BaseModel):
    """Points to the library model for one operating mode of a PHEV."""

    model_key: str
    version: int = Field(ge=1)
    model_digest: Optional[str] = None

    @property
    def path(self) -> str:
        """The model's path in the library, ``<model_key>/v<N>``."""
        return f"{self.model_key}/v{self.version}"


class PhevModes(BaseModel):
    """The two models that together describe a PHEV."""

    #: Runs on the battery and predicts electricity.
    charge_depleting: PhevModeModel
    #: Runs on fuel once the battery is empty and predicts fuel.
    charge_sustaining: PhevModeModel


class PhevMetadata(BaseModel):
    """The ``metadata.json`` of a PHEV library entry.

    The library holds one model for each operating mode of a PHEV. This entry
    names the whole vehicle and pins the version of both models, so a consumer
    such as routee-compass can find the pair from one key. It has no estimator
    of its own and cannot be loaded as a ``Model``.
    """

    vehicle: Vehicle
    modes: PhevModes
    schema_version: int = SCHEMA_VERSION
    #: ``make/vehicle_slug/year/config_slug``, where the config slug is the one
    #: the mode models share once the mode is left out.
    model_key: str

    @field_validator("vehicle", mode="after")
    @classmethod
    def _is_phev(cls, v: Vehicle) -> Vehicle:
        if v.powertrain_type != PowertrainType.PHEV:
            raise ValueError(
                "a PHEV entry must have the powertrain type 'PHEV', got "
                f"'{v.powertrain_type.name}'"
            )
        return v


def is_phev_entry(metadata_dict: dict) -> bool:
    """Return True if a parsed ``metadata.json`` is a PHEV entry, not a model."""
    return "modes" in metadata_dict


def phev_load_message(name: str, mode_paths: list[str]) -> str:
    """Explain why a PHEV entry cannot be loaded as a single model."""
    return (
        f"'{name}' is a plug-in hybrid with one model for each operating mode. "
        "Load the mode you need:\n"
        + "\n".join(f'    pt.load_model("{p}")' for p in mode_paths)
    )
