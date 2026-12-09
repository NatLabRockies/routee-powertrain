"""Loaders refuse to unpickle an estimator binary unless the caller opts in.

The stored digests do not protect against a hostile binary: they travel inside
the artifact, so an attacker recomputes them. These tests build exactly that
artifact and check that no default load path runs it.
"""

import base64
import hashlib
import json
import pickle
import shutil
import tarfile
import zipfile
from pathlib import Path
from unittest import TestCase

import routee.powertrain as pt
from routee.powertrain.core.digest import compute_model_digest
from routee.powertrain.core.metadata import Metadata
from routee.powertrain.estimators.ngboost_estimator import NGBoostEstimator
from routee.powertrain.estimators.onnx import ONNXEstimator
from routee.powertrain.io.archive import (
    PICKLE_RISK_URL,
    check_pickle_allowed,
    load_archive,
    load_archive_bytes,
    load_model_directory,
    load_tar_archive,
)
from routee.powertrain.io.legacy import VehicleIdentity, convert_legacy_json
from routee.powertrain.registry.local import LocalRegistry

BUNDLED_ROOT = Path(pt.__file__).parent / "resources" / "bundled_registry" / "v2"
BUNDLED_ID = "toyota/rav4_xle_ice/2022/rf_fe510e40/v1"


class _TouchOnUnpickle:
    """Unpickling this object creates a marker file."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


class TestPickleGate(TestCase):
    def setUp(self) -> None:
        self.out_path = Path("tmp_pickle_gate").resolve()
        shutil.rmtree(self.out_path, ignore_errors=True)
        self.out_path.mkdir()
        self.marker = self.out_path / "payload_ran"
        self.payload = pickle.dumps(_TouchOnUnpickle(self.marker))

        # A registry tree holding one hostile model at the bundled model's id.
        self.registry_root = self.out_path / "registry"
        self.model_dir = self.registry_root / "v2" / BUNDLED_ID
        shutil.copytree(BUNDLED_ROOT / BUNDLED_ID, self.model_dir)
        (self.model_dir / "model.onnx").unlink()
        (self.model_dir / "model.joblib").write_bytes(self.payload)

        metadata = json.loads((self.model_dir / "metadata.json").read_text())
        estimator = metadata["estimator"]
        estimator["estimator_type"] = "NGBoostEstimator"
        estimator["model_file"] = "model.joblib"
        # Recompute both digests, as an attacker would, so they verify.
        estimator["estimator_sha256"] = hashlib.sha256(self.payload).hexdigest()
        metadata["model_digest"] = compute_model_digest(
            Metadata.model_validate(metadata)
        )
        (self.model_dir / "metadata.json").write_text(json.dumps(metadata))

    def tearDown(self) -> None:
        shutil.rmtree(self.out_path, ignore_errors=True)

    def _assert_refused(self, load) -> None:
        with self.assertRaisesRegex(ValueError, "allow_pickle=True"):
            load()
        self.assertFalse(self.marker.exists(), "the pickle payload ran")

    def _zip(self) -> Path:
        path = self.out_path / "model.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for f in self.model_dir.iterdir():
                zf.write(f, f.name)
        return path

    def _tar(self) -> Path:
        path = self.out_path / "model.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            for f in self.model_dir.iterdir():
                tf.add(f, f.name)
        return path

    def test_directory_refused(self) -> None:
        self._assert_refused(lambda: load_model_directory(self.model_dir))
        self._assert_refused(lambda: pt.Model.from_file(self.model_dir))
        self._assert_refused(lambda: pt.load_model(self.model_dir))

    def test_zip_refused(self) -> None:
        path = self._zip()
        self._assert_refused(lambda: load_archive(path))
        self._assert_refused(lambda: load_archive_bytes(path.read_bytes()))
        self._assert_refused(lambda: pt.load_model(path))

    def test_tar_refused(self) -> None:
        path = self._tar()
        self._assert_refused(lambda: load_tar_archive(path))
        self._assert_refused(lambda: pt.load_model(path))

    def test_registry_refused(self) -> None:
        registry = LocalRegistry(self.registry_root)
        self._assert_refused(lambda: registry.load(BUNDLED_ID))
        self._assert_refused(lambda: pt.load_model(BUNDLED_ID, registry=registry))

    def test_legacy_conversion_refused(self) -> None:
        fs_id = "grade_dec&speed_mph"
        column = {"units": "x", "dtype": "float32", "constraints": {}}
        legacy = {
            "metadata": {
                "config": {
                    "vehicle_description": "Legacy Camry",
                    "powertrain_type": "ICE",
                    "feature_sets": [
                        {
                            "features": [
                                {"name": "speed_mph", **column},
                                {"name": "grade_dec", **column},
                            ]
                        }
                    ],
                    "distance": {"name": "miles", **column},
                    "target": {"targets": [{"name": "gallons", **column}]},
                    "predict_method": "rate",
                },
            },
            "errors": {"estimator_errors": {fs_id: {"error_by_target": {}}}},
            "all_estimators": {
                fs_id: {
                    "estimator_constructor_type": "NGBoostEstimator",
                    "estimator": {
                        "ngboost_model": base64.b64encode(self.payload).decode()
                    },
                }
            },
        }
        json_path = self.out_path / "legacy.json"
        json_path.write_text(json.dumps(legacy))
        identity = VehicleIdentity(make="toyota", model="camry", year=2016)
        self._assert_refused(
            lambda: convert_legacy_json(json_path, self.out_path / "out", identity)
        )

    def test_opt_in_logs_warning(self) -> None:
        with self.assertLogs("routee.powertrain.io.archive", "WARNING") as logs:
            check_pickle_allowed("NGBoostEstimator", NGBoostEstimator, True)
        self.assertIn("allow_pickle=True", logs.output[0])
        self.assertIn(PICKLE_RISK_URL, logs.output[0])

    def test_no_warning_without_pickle(self) -> None:
        with self.assertNoLogs("routee.powertrain.io.archive", "WARNING"):
            check_pickle_allowed("ONNXEstimator", ONNXEstimator, False)
            check_pickle_allowed("ONNXEstimator", ONNXEstimator, True)

    def test_onnx_needs_no_opt_in(self) -> None:
        model = LocalRegistry(BUNDLED_ROOT.parent).load(BUNDLED_ID)
        self.assertEqual(type(model.estimator).__name__, "ONNXEstimator")
