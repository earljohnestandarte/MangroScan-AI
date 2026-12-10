from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.spatial.age import CAN_GIO_REFERENCE_MODEL, GrowthModelRegistry, with_presentation_age
from app.spatial.trees import SpatialRepository


def model(**changes):
    value = {
        "model_id": "synthetic-power",
        "scientific_name": "Avicennia testensis",
        "taxonomic_level": "species",
        "model_family": "power",
        "published_relationship": "height = theta1 * age ** theta2",
        "coefficients": {"theta1": 2.0, "theta2": 0.5},
        "required_measurement": "complete_height_m",
        "input_unit": "m",
        "output_unit": "years",
        "valid_measurement_range": [2.0, 20.0],
        "valid_age_range_years": [1.0, 100.0],
        "geographic_applicability": "Synthetic tests only",
        "environmental_applicability": "Synthetic tests only",
        "stand_conditions": "Synthetic tests only",
        "measurement_protocol": "complete_total_height",
        "publication_title": "Synthetic test fixture",
        "authors": ["Test suite"],
        "publication_year": 2026,
        "source_url": "https://example.invalid/test-fixture",
        "source_location": "Test fixture",
        "validation_status": "approved_for_individual_estimation",
        "known_limitations": ["Not a production model."],
        "source_verification_status": "synthetic_test_only",
    }
    value.update(changes)
    return value


def provisional_species():
    return {
        "scientific_name": "Avicennia testensis",
        "identification_status": "provisional",
    }


def test_power_inverse_and_provisional_status() -> None:
    registry = GrowthModelRegistry([model()])
    result = registry.estimate(
        provisional_species(), {"height": {"status": "complete", "value_m": 6.0}}
    )
    assert result["value_years"] == 9.0
    assert result["status"] == "provisional_species_based_approximation"
    assert result["measurement_inputs"]["complete_height_m"] == 6.0


@pytest.mark.parametrize(
    ("family", "coefficients", "value", "expected"),
    [
        ("gompertz", {"theta1": 20.0, "theta2": 2.0, "theta3": 0.1}, 0.0, 10.0),
        ("logistic", {"theta1": 20.0, "theta2": 3.0, "theta3": 0.1}, 0.0, 10.0),
        ("monomolecular", {"theta1": 20.0, "theta2": 0.5, "theta3": 0.1}, 0.0, 10.0),
    ],
)
def test_inverse_model_families(family, coefficients, value, expected) -> None:
    if family == "gompertz":
        value = 20.0 * math.exp(-2.0 * math.exp(-0.1 * expected))
    elif family == "logistic":
        value = 20.0 / (1.0 + 3.0 * math.exp(-0.1 * expected))
    else:
        value = 20.0 * (1.0 - 0.5 * math.exp(-0.1 * expected))
    registry = GrowthModelRegistry(
        [model(model_id=family, model_family=family, coefficients=coefficients)]
    )
    result = registry.estimate(
        provisional_species(), {"height": {"status": "complete", "value_m": value}}
    )
    assert result["value_years"] == pytest.approx(expected)


def test_incomplete_height_and_out_of_range_are_rejected() -> None:
    registry = GrowthModelRegistry([model()])
    incomplete = registry.estimate(
        provisional_species(), {"height": {"status": "lower_bound", "value_m": 6.0}}
    )
    assert incomplete["status"] == "unavailable_due_to_missing_measurement"
    outside = registry.estimate(
        provisional_species(), {"height": {"status": "complete", "value_m": 30.0}}
    )
    assert outside["status"] == "unavailable_due_to_out_of_range"


def test_dbh_protocol_must_match_and_rejected_diameter_is_not_used() -> None:
    definition = model(
        required_measurement="dbh_cm",
        input_unit="cm",
        measurement_protocol="dbh_at_1_3_m",
        valid_measurement_range=[1.0, 50.0],
    )
    registry = GrowthModelRegistry([definition])
    result = registry.estimate(
        provisional_species(),
        {
            "trunk_diameter": {
                "status": "experimental",
                "value_m": 0.12,
                "protocol": "horizontal_trunk_diameter_at_recorded_elevation",
            }
        },
    )
    assert result["status"] == "unavailable_due_to_protocol"


def test_invalid_coefficients_are_rejected() -> None:
    invalid = model(coefficients={"theta1": 2.0, "theta2": 0.0})
    with pytest.raises(ValueError, match="coefficients"):
        GrowthModelRegistry([invalid])


def test_verified_reference_is_registered_but_not_used_for_individuals() -> None:
    registry = GrowthModelRegistry([deepcopy(CAN_GIO_REFERENCE_MODEL)])
    result = registry.estimate(
        {"scientific_name": "Rhizophora apiculata", "identification_status": "confirmed"},
        {
            "trunk_diameter": {
                "status": "complete",
                "value_m": 0.05,
                "protocol": "stand_mean_main_stem_dbh_at_1_3_m",
            }
        },
    )
    assert result["value_years"] is None
    assert result["status"] == "unavailable_due_to_missing_applicable_growth_model"
    assert result["models_considered"] == [CAN_GIO_REFERENCE_MODEL["model_id"]]


def test_species_assignment_persists_after_repository_restart(tmp_path: Path) -> None:
    dataset = tmp_path / "site"
    dataset.mkdir()
    (dataset / "trees.json").write_text(
        json.dumps({"trees": [{"tree_id": "tree-1", "measurements": {}}]}),
        encoding="utf-8",
    )
    repository = SpatialRepository(tmp_path)
    repository.assign_species(
        "site",
        "tree-1",
        assignment={
            "scientific_name": "Avicennia spp.",
            "taxonomic_level": "genus",
            "identification_method": "manual_visual_assessment",
            "identification_status": "provisional",
            "qualitative_confidence": "low",
            "visual_evidence": ["pencil-like pneumatophores"],
            "image_references": ["cubemaps/scan-00-f.jpg"],
            "notes": None,
            "verification_status": "unverified",
        },
    )
    reopened = SpatialRepository(tmp_path).tree("site", "tree-1")
    assert reopened["species"]["scientific_name"] == "Avicennia spp."
    assert reopened["age"]["status"] == "unavailable_due_to_missing_applicable_growth_model"


def test_species_update_requires_api_authentication(tmp_path: Path) -> None:
    spatial = tmp_path / "spatial" / "site"
    spatial.mkdir(parents=True)
    (spatial / "trees.json").write_text(
        json.dumps({"trees": [{"tree_id": "tree-1", "measurements": {}}]}),
        encoding="utf-8",
    )
    (spatial / "dataset-manifest.json").write_text(
        json.dumps({"dataset_id": "site"}), encoding="utf-8"
    )
    settings = Settings(
        api_keys="test-key",
        output_dir=tmp_path / "outputs",
        spatial_output_dir=tmp_path / "spatial",
        model_warmup=False,
    )
    with TestClient(create_app(settings=settings)) as client:
        path = "/api/v1/spatial/datasets/site/trees/tree-1/species"
        assert client.put(path, json={"scientific_name": "Avicennia spp."}).status_code == 401
        response = client.put(
            path,
            headers={"X-API-Key": "test-key"},
            json={
                "scientific_name": "Avicennia spp.",
                "taxonomic_level": "genus",
                "identification_status": "provisional",
            },
        )
        assert response.status_code == 200
        assert response.json()["species"]["verification_status"] == "unverified"
        inventory = client.get(
            "/api/v1/spatial/datasets/site/trees",
            headers={"X-API-Key": "test-key"},
            params={"species": "Avicennia spp.", "age_available": False, "sort_by": "species"},
        )
        assert inventory.status_code == 200
        assert [tree["tree_id"] for tree in inventory.json()["trees"]] == ["tree-1"]
        exported = client.get(
            "/api/v1/spatial/datasets/site/export", headers={"X-API-Key": "test-key"}
        )
        assert exported.status_code == 200
        assert exported.json()["schema_version"] == "3.0.0"
        models = client.get("/api/v1/spatial/growth-models").json()["models"]
        assert models[0]["source_verification_status"] == "source_and_table_verified"


def test_presentation_age_uses_saved_sizes_and_leaves_scientific_age_intact() -> None:
    measurement = {
        "unit": "m",
        "source": "full-resolution transformed E57 scan caches",
        "vertical_axis_index": 2,
        "vertical_direction_sign": 1,
    }
    tree = {
        "membership": {"sha256": "saved"},
        "age": {"value_years": None},
        "measurements": {
            "height": {**measurement, "status": "lower_bound", "value_m": 3.4},
            "trunk_diameter": {
                **measurement,
                "status": "experimental",
                "protocol": "horizontal_trunk_diameter_at_recorded_elevation",
                "value_m": 0.19,
                "measurement_height_above_local_base_m": 2.03,
            },
        },
    }
    result = with_presentation_age("site-001", tree)
    assert result["age"]["value_years"] is None
    assert result["presentation_age"]["status"] == "illustrative_unverified"
    assert result["presentation_age"]["value_years"] == 20
    assert result["presentation_age"]["outside_reference_age_range"]
    diameter = result["presentation_age"]["measurement_inputs"]["horizontal_trunk_diameter"]
    assert diameter["value_cm"] == 19
    assert diameter["section_height_m"] == 2.03
    assert "presentation_age" not in tree
    assert "presentation_age" not in with_presentation_age("other-site", tree)

    tree["measurements"]["trunk_diameter"]["status"] = "unavailable"
    result = with_presentation_age("site-001", tree)["presentation_age"]
    assert result["value_years"] == 10
    assert list(result["measurement_inputs"]) == ["height_lower_bound"]

    tree["measurements"]["height"]["vertical_direction_sign"] = -1
    assert with_presentation_age("site-001", tree)["presentation_age"]["value_years"] is None
