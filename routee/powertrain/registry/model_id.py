from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional

from pydantic import BaseModel, ConfigDict, field_validator

from routee.powertrain.core.pydantic_fields import YearField
from routee.powertrain.core.year import format_year, parse_year

if TYPE_CHECKING:
    from routee.powertrain.core.metadata import Metadata

_VERSION_RE = re.compile(r"^v(\d+)$")


class ModelKey(BaseModel):
    """A model's intrinsic, version-less identity.

    ``make``/``vehicle_slug``/``year``/``config_slug`` are all pure functions
    of a model's metadata, so a ``ModelKey`` is fully determined the moment a
    model is trained — unlike ``version``, which is a registry coordinate
    assigned when the model is placed into a registry. ``vehicle_slug`` is
    *derived* (via ``derive_vehicle_slug``) as the ``model`` name plus the
    coarse powertrain family — e.g. ``camry_ice``, ``volt_phev``.
    ``Model.key`` exposes this, so every model self-describes its identity
    without needing a registry.

    Frozen (and therefore hashable) so it can be used as a grouping key that
    collapses the versions of one model.
    """

    model_config = ConfigDict(frozen=True)

    make: str
    vehicle_slug: str
    year: YearField
    config_slug: str

    @field_validator("make", "vehicle_slug", "config_slug", mode="after")
    @classmethod
    def _lowercase(cls, v: str) -> str:
        return v.lower()

    @classmethod
    def from_metadata(cls, metadata: Metadata) -> ModelKey:
        """Derive the version-less identity from a model's metadata."""
        from routee.powertrain.registry.slug import (
            derive_config_slug,
            derive_vehicle_slug,
        )

        return cls(
            make=metadata.vehicle.make,
            vehicle_slug=derive_vehicle_slug(metadata),
            year=metadata.vehicle.year,
            config_slug=derive_config_slug(metadata),
        )

    @classmethod
    def from_path(cls, path: str) -> ModelKey:
        """Parse a ModelKey from a ``make/vehicle_slug/year/config_slug`` path."""
        parts = [p for p in path.strip("/").split("/") if p]
        if len(parts) != 4:
            raise ValueError(
                f"Cannot parse model key from path '{path}'. "
                f"Expected <make>/<vehicle_slug>/<year>/<config_slug>, "
                f"got {len(parts)} segments."
            )
        make, vehicle_slug, year_str, config_slug = parts
        return cls(
            make=make,
            vehicle_slug=vehicle_slug,
            year=parse_year(year_str),
            config_slug=config_slug,
        )

    def to_path(self) -> str:
        """Build the version-less registry path prefix for this model."""
        return (
            f"{self.make}/{self.vehicle_slug}/"
            f"{format_year(self.year)}/{self.config_slug}"
        )

    def __str__(self) -> str:
        return self.to_path()


class ModelId(BaseModel):
    """Uniquely identifies a model in the registry.

    A ``config_slug`` disambiguates multiple models for the same vehicle/year —
    e.g. ``rf_steady_a1b2c3d4``, ``ngb_96224f1f``. The slug is *derived* from the
    model's metadata (architecture + optional ``config.variant`` + feature-set
    hash) via ``derive_config_slug``; it is not stored separately. The full
    feature composition and estimator architecture live in the archive's
    ``metadata.json`` (and in ``index.json`` for registry-level search).

    A ``ModelId`` is a :class:`ModelKey` (the intrinsic, version-less identity,
    derivable from metadata) plus a registry ``version`` (the only coordinate a
    registry assigns). Use ``id.key`` to get the version-less identity, or
    ``ModelId.from_key(key, version)`` / ``from_metadata(metadata, version)`` to
    attach a version. ``from_path`` reconstructs one from the frozen registry
    path.
    """

    make: str
    vehicle_slug: str
    year: YearField
    config_slug: str
    version: int

    def __init__(
        self,
        make: object = None,
        vehicle_slug: object = None,
        year: object = None,
        config_slug: object = None,
        version: object = None,
        **data: object,
    ) -> None:
        # Preserve positional construction
        # (make, vehicle_slug, year, config_slug, version)
        # while still routing through pydantic validation.
        if make is not None:
            data["make"] = make
        if vehicle_slug is not None:
            data["vehicle_slug"] = vehicle_slug
        if year is not None:
            data["year"] = year
        if config_slug is not None:
            data["config_slug"] = config_slug
        if version is not None:
            data["version"] = version
        super().__init__(**data)

    @field_validator("make", "vehicle_slug", "config_slug", mode="after")
    @classmethod
    def _lowercase(cls, v: str) -> str:
        return v.lower()

    @property
    def key(self) -> ModelKey:
        """The version-less identity — everything except the registry version."""
        return ModelKey(
            make=self.make,
            vehicle_slug=self.vehicle_slug,
            year=self.year,
            config_slug=self.config_slug,
        )

    @classmethod
    def from_key(cls, key: ModelKey, version: int) -> ModelId:
        """Attach a registry ``version`` to a version-less ``ModelKey``."""
        return cls(
            make=key.make,
            vehicle_slug=key.vehicle_slug,
            year=key.year,
            config_slug=key.config_slug,
            version=version,
        )

    @classmethod
    def from_metadata(cls, metadata: Metadata, version: int) -> ModelId:
        """Mint a ModelId from a model's metadata plus a registry version.

        This is the canonical constructor: the version-less identity is derived
        from ``metadata`` (via ``ModelKey.from_metadata``), so the only
        registry-assigned coordinate is ``version``.

        Args:
            metadata: the model metadata
            version: the registry version (positive integer)

        Returns: a ModelId instance
        """
        return cls.from_key(ModelKey.from_metadata(metadata), version)

    @classmethod
    def from_path(cls, path: str) -> ModelId:
        """Parse a ModelId from a path string.

        Expected format: ``make/vehicle_slug/year/config_slug/v<N>``

        Args:
            path: a ``/``-separated path string

        Returns: a ModelId instance

        Raises:
            ValueError: if the path cannot be parsed as a valid model id
        """
        parts = [p for p in path.strip("/").split("/") if p]

        if len(parts) != 5:
            raise ValueError(
                f"Cannot parse model id from path '{path}'. "
                f"Expected <make>/<vehicle_slug>/<year>/<config_slug>/v<N>, "
                f"got {len(parts)} segments."
            )

        make, vehicle_slug, year_str, config_slug, version_dir = parts

        match = _VERSION_RE.match(version_dir)
        if not match:
            raise ValueError(
                f"Version segment '{version_dir}' does not match expected pattern v<N>"
            )

        return cls(
            make=make,
            vehicle_slug=vehicle_slug,
            year=parse_year(year_str),
            config_slug=config_slug,
            version=int(match.group(1)),
        )

    def to_path(self) -> str:
        """
        Build the registry path for this model.

        Returns: e.g. "toyota/camry_ice/2016/rf_default/v1"
        """
        return f"{self.key.to_path()}/v{self.version}"

    def __str__(self) -> str:
        return (
            f"{self.make}/{self.vehicle_slug}/{format_year(self.year)}/"
            f"{self.config_slug}/v{self.version}"
        )


class ModelInfo(BaseModel):
    """Lightweight model summary returned from registry queries (no binary data)."""

    model_id: ModelId
    #: The bare metadata ``vehicle.model`` name (e.g. ``"camry"``), as distinct
    #: from the derived ``model_id.vehicle_slug`` (e.g. ``"camry_ice"``).
    #: ``query(model=...)`` matches either. ``None`` for entries indexed before
    #: this field existed.
    vehicle_model: Optional[str] = None
    estimator_type: str
    feature_names: List[str]
    target_names: List[str]
    powertrain_type: str
    vehicle_description: str
    architecture_tag: str = "unknown"
    input_spec: Optional[dict] = None
    path: Optional[str] = None
    mass_lbs: Optional[float] = None
    usable_battery_capacity_kwh: Optional[float] = None
    fuel_type: Optional[str] = None
    drivetrain: Optional[str] = None
    engine: Optional[str] = None
    trim: Optional[str] = None
    #: The model's registry-independent instance identity (``sha256:<hex>``),
    #: read from ``metadata.json``. ``None`` for models published before
    #: digests existed.
    model_digest: Optional[str] = None
    #: For a model that covers one state of its vehicle, such as one mode of a
    #: PHEV, the key of the composite entry that names the whole vehicle, e.g.
    #: ``chevrolet/volt_phev/2016/rf_c3326385``. Consumers that need the whole
    #: vehicle, such as routee-compass, use this key.
    composite_key: Optional[str] = None

    def __repr__(self) -> str:
        lines = [
            "\n\nModelInfo:",
            f"  model_id:       {self.model_id.to_path()}",
            f"  description:    {self.vehicle_description}",
            f"  year:           {format_year(self.model_id.year)}",
            f"  make:           {self.model_id.make}",
            f"  model:          {self.vehicle_model}",
            f"  vehicle_slug:   {self.model_id.vehicle_slug}",
            f"  powertrain:     {self.powertrain_type}",
            f"  config_slug:    {self.model_id.config_slug}",
            f"  architecture:   {self.architecture_tag}",
            f"  estimator:      {self.estimator_type}",
            f"  features:       {self.feature_names}",
            f"  targets:        {self.target_names}",
            f"  mass_lbs:       {self.mass_lbs}",
            f"  battery_kwh:    {self.usable_battery_capacity_kwh}",
            f"  fuel_type:      {self.fuel_type}",
            f"  drivetrain:     {self.drivetrain}",
            f"  engine:         {self.engine}",
            f"  trim:           {self.trim}",
        ]
        if self.composite_key is not None:
            lines.append(f"  composite_key:  {self.composite_key}")
        if self.model_digest is not None:
            from routee.powertrain.core.digest import short_digest

            lines.append(f"  digest:         {short_digest(self.model_digest)}")
        return "\n".join(lines)
