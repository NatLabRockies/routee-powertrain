from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from routee.powertrain.core.metadata import SCHEMA_VERSION
from routee.powertrain.core.model_config import Vehicle


class ModelReference(BaseModel):
    """Points to one version of a model in the same library."""

    model_key: str
    version: int = Field(ge=1)
    model_digest: Optional[str] = None

    @property
    def path(self) -> str:
        """The model's path in the library, ``<model_key>/v<N>``."""
        return f"{self.model_key}/v{self.version}"


class Composite(BaseModel):
    """The models that together describe one vehicle."""

    #: Says what the models are and so how to combine them, e.g. ``"phev"``. The
    #: rule for switching between the models belongs to the consumer.
    type: str
    #: Each model by the vehicle state it covers, e.g. ``charge_depleting``.
    models: Dict[str, ModelReference]


class CompositeMetadata(BaseModel):
    """The ``metadata.json`` of a composite library entry.

    Some vehicles need a separate model for each state they can be in, such as a
    PHEV running on its battery or on fuel. A composite entry names the whole
    vehicle and pins the version of every model, so a consumer such as
    routee-compass can find them all from one key. It has no estimator of its
    own and cannot be loaded as a ``Model``.
    """

    vehicle: Vehicle
    composite: Composite
    schema_version: int = SCHEMA_VERSION
    #: ``make/vehicle_slug/year/config_slug``, where the config slug is the one
    #: the models share once the vehicle state is left out.
    model_key: str


def is_composite_entry(metadata_dict: dict) -> bool:
    """Return True if a parsed ``metadata.json`` is a composite entry, not a model."""
    return "composite" in metadata_dict


def composite_load_message(name: str, model_paths: List[str]) -> str:
    """Explain why a composite entry cannot be loaded as a single model."""
    return (
        f"'{name}' is a vehicle with a separate model for each of its states. "
        "Load the model you need:\n"
        + "\n".join(f'    pt.load_model("{p}")' for p in model_paths)
    )
