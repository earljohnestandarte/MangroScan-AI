from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

UNAVAILABLE_REASONS = {
    "unknown_species": "Unavailable due to uncertain species identification.",
    "unsupported_species": "Unavailable due to unsupported species.",
    "missing_model": "Unavailable due to a missing applicable growth model.",
    "missing_measurement": "Unavailable due to missing required structural measurements.",
    "protocol": "Unavailable because the available measurement protocol does not match the model.",
    "out_of_range": "Unavailable because the measurement is outside the model's validated range.",
}

SUPPORTED_MANUAL_TAXA = {
    "Avicennia spp.",
    "Bruguiera spp.",
    "Ceriops spp.",
    "Nypa fruticans",
    "Rhizophora spp.",
    "Sonneratia spp.",
}


def unavailable(status: str, reason: str, *, considered: list[str] | None = None) -> dict[str, Any]:
    return {
        "value_years": None,
        "status": status,
        "reason": reason,
        "growth_model_id": None,
        "growth_model_source": None,
        "measurement_inputs": {},
        "scientific_limitations": [
            "Terrestrial LiDAR measures structure, not biological age.",
            "Age remains unavailable unless species, measurement protocol, and model "
            "applicability all match.",
        ],
        "validation_status": "not_calculated",
        "models_considered": considered or [],
    }


def initial_age_result() -> dict[str, Any]:
    return unavailable(
        "unavailable_due_to_missing_applicable_growth_model", UNAVAILABLE_REASONS["missing_model"]
    )


class GrowthModelRegistry:
    """Validated, declarative age-growth relationships; equation strings are never executed."""

    REQUIRED_FIELDS = {
        "model_id",
        "scientific_name",
        "taxonomic_level",
        "model_family",
        "published_relationship",
        "coefficients",
        "required_measurement",
        "input_unit",
        "output_unit",
        "valid_measurement_range",
        "valid_age_range_years",
        "geographic_applicability",
        "environmental_applicability",
        "stand_conditions",
        "measurement_protocol",
        "publication_title",
        "authors",
        "publication_year",
        "source_url",
        "source_location",
        "validation_status",
        "known_limitations",
        "source_verification_status",
    }
    EXECUTABLE_FAMILIES = {"power", "gompertz", "logistic", "monomolecular", "tabulated_linear"}

    def __init__(self, models: list[dict[str, Any]] | None = None) -> None:
        self.models: dict[str, dict[str, Any]] = {}
        for model in models or []:
            self.register(model)

    def register(self, model: dict[str, Any]) -> dict[str, Any]:
        missing = self.REQUIRED_FIELDS - set(model)
        if missing:
            raise ValueError(f"Growth model is missing fields: {', '.join(sorted(missing))}")
        model_id = str(model["model_id"])
        if not model_id or model_id in self.models:
            raise ValueError("Growth model identifiers must be non-empty and unique")
        if model["model_family"] not in self.EXECUTABLE_FAMILIES:
            raise ValueError("Unsupported growth model family")
        if model["output_unit"] != "years":
            raise ValueError("Growth model output must be years")
        low, high = model["valid_measurement_range"]
        age_low, age_high = model["valid_age_range_years"]
        if not (0 <= float(low) < float(high) and 0 <= float(age_low) < float(age_high)):
            raise ValueError("Growth model ranges must be finite and increasing")
        self._validate_parameters(model)
        saved = deepcopy(model)
        self.models[model_id] = saved
        return deepcopy(saved)

    @staticmethod
    def _validate_parameters(model: dict[str, Any]) -> None:
        coefficients = model["coefficients"]
        family = model["model_family"]
        if family == "tabulated_linear":
            ages = coefficients.get("ages_years")
            values = coefficients.get("measurement_values")
            if not ages or not values or len(ages) != len(values) or len(ages) < 2:
                raise ValueError("Tabulated models need paired age and measurement values")
            if any(b <= a for a, b in zip(ages, ages[1:], strict=False)) or any(
                b <= a for a, b in zip(values, values[1:], strict=False)
            ):
                raise ValueError("Tabulated age and measurement values must increase uniquely")
            return
        names = {"power": {"theta1", "theta2"}}.get(family, {"theta1", "theta2", "theta3"})
        if set(coefficients) != names or any(
            not math.isfinite(float(value)) or float(value) <= 0 for value in coefficients.values()
        ):
            raise ValueError("Growth model coefficients must be finite, positive, and complete")

    def list_models(self) -> list[dict[str, Any]]:
        return [deepcopy(model) for model in self.models.values()]

    @staticmethod
    def _species_name(species: dict[str, Any] | str | None) -> str | None:
        if isinstance(species, str):
            return species
        if species:
            return species.get("scientific_name") or species.get("name")
        return None

    @staticmethod
    def _measurement(
        model: dict[str, Any], measurements: dict[str, Any]
    ) -> tuple[float | None, str | None, dict[str, Any]]:
        required = model["required_measurement"]
        if required == "complete_height_m":
            record = measurements.get("height", {})
            if record.get("status") != "complete" or record.get("value_m") is None:
                return None, "missing_measurement", record
            return float(record["value_m"]), None, record
        if required == "dbh_cm":
            record = measurements.get("trunk_diameter", {})
            if record.get("value_m") is None:
                return None, "missing_measurement", record
            if record.get("protocol") != model["measurement_protocol"]:
                return None, "protocol", record
            return float(record["value_m"]) * 100.0, None, record
        raise ValueError(f"Unsupported required measurement: {required}")

    @staticmethod
    def _inverse(model: dict[str, Any], value: float) -> float:
        family = model["model_family"]
        c = model["coefficients"]
        if family == "power":
            return (value / c["theta1"]) ** (1.0 / c["theta2"])
        if family == "gompertz":
            inner = -math.log(value / c["theta1"]) / c["theta2"]
            if inner <= 0:
                raise ValueError("Measurement has no unique solution in the model domain")
            return -math.log(inner) / c["theta3"]
        if family == "logistic":
            inner = (c["theta1"] / value - 1.0) / c["theta2"]
            if inner <= 0:
                raise ValueError("Measurement has no unique solution in the model domain")
            return -math.log(inner) / c["theta3"]
        if family == "monomolecular":
            inner = (1.0 - value / c["theta1"]) / c["theta2"]
            if inner <= 0:
                raise ValueError("Measurement has no unique solution in the model domain")
            return -math.log(inner) / c["theta3"]
        ages = c["ages_years"]
        values = c["measurement_values"]
        for index in range(len(values) - 1):
            if values[index] <= value <= values[index + 1]:
                fraction = (value - values[index]) / (values[index + 1] - values[index])
                return ages[index] + fraction * (ages[index + 1] - ages[index])
        if value == values[-1]:
            return float(ages[-1])
        raise ValueError("Measurement has no solution in the tabulated domain")

    def estimate(
        self,
        species: dict[str, Any] | str | None,
        measurements: dict[str, Any],
        *,
        site_conditions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        name = self._species_name(species)
        status = species.get("identification_status") if isinstance(species, dict) else None
        if not name or (isinstance(species, dict) and status in {None, "unknown"}):
            return unavailable(
                "unavailable_due_to_uncertain_species_identification",
                UNAVAILABLE_REASONS["unknown_species"],
            )
        candidates = [
            model
            for model in self.models.values()
            if model["scientific_name"].casefold() == name.casefold()
        ]
        if not candidates:
            if name in SUPPORTED_MANUAL_TAXA:
                return unavailable(
                    "unavailable_due_to_missing_applicable_growth_model",
                    UNAVAILABLE_REASONS["missing_model"],
                )
            return unavailable(
                "unavailable_due_to_unsupported_species",
                UNAVAILABLE_REASONS["unsupported_species"],
            )
        considered = [model["model_id"] for model in candidates]
        eligible = [
            model
            for model in candidates
            if model["validation_status"] == "approved_for_individual_estimation"
        ]
        if not eligible:
            return unavailable(
                "unavailable_due_to_missing_applicable_growth_model",
                UNAVAILABLE_REASONS["missing_model"],
                considered=considered,
            )
        last_issue = "missing_model"
        for model in eligible:
            required_site = model.get("required_site_conditions", {})
            if any(
                (site_conditions or {}).get(key) != value for key, value in required_site.items()
            ):
                continue
            value, issue, record = self._measurement(model, measurements)
            if issue:
                last_issue = issue
                continue
            low, high = model["valid_measurement_range"]
            if value is None or not low <= value <= high:
                last_issue = "out_of_range"
                continue
            try:
                years = self._inverse(model, value)
            except (ValueError, ZeroDivisionError, OverflowError):
                last_issue = "out_of_range"
                continue
            age_low, age_high = model["valid_age_range_years"]
            if not math.isfinite(years) or not age_low <= years <= age_high:
                last_issue = "out_of_range"
                continue
            provisional = isinstance(species, dict) and status != "confirmed"
            return {
                "value_years": round(years, 1),
                "status": "provisional_species_based_approximation"
                if provisional
                else "literature_based_approximation",
                "reason": "Conditional on the assigned species and the cited growth relationship."
                if provisional
                else None,
                "growth_model_id": model["model_id"],
                "growth_model_source": {
                    "publication_title": model["publication_title"],
                    "authors": model["authors"],
                    "publication_year": model["publication_year"],
                    "source_url": model["source_url"],
                    "source_location": model["source_location"],
                },
                "measurement_inputs": {model["required_measurement"]: value, "record": record},
                "scientific_limitations": deepcopy(model["known_limitations"]),
                "validation_status": model["validation_status"],
                "models_considered": considered,
            }
        return unavailable(
            f"unavailable_due_to_{last_issue}",
            UNAVAILABLE_REASONS.get(last_issue, UNAVAILABLE_REASONS["missing_model"]),
            considered=considered,
        )


CAN_GIO_REFERENCE_MODEL = {
    "model_id": "fao_can_gio_r_apiculata_main_stem_dbh_table_1993",
    "scientific_name": "Rhizophora apiculata",
    "taxonomic_level": "species",
    "model_family": "tabulated_linear",
    "published_relationship": (
        "Published stand-age versus mean main-stem DBH table; linear interpolation is an "
        "implementation aid and is not a published individual-tree equation."
    ),
    "coefficients": {
        "ages_years": [3, 4, 5, 6, 7, 8, 9, 10, 11, 15],
        "measurement_values": [1.86, 2.44, 3.03, 3.53, 4.59, 5.39, 5.87, 6.33, 6.51, 7.45],
    },
    "required_measurement": "dbh_cm",
    "input_unit": "cm",
    "output_unit": "years",
    "valid_measurement_range": [1.86, 7.45],
    "valid_age_range_years": [3, 15],
    "geographic_applicability": "Can Gio District, southern Vietnam",
    "environmental_applicability": (
        "Three tidal-inundation soil classes reported for Can Gio plantations"
    ),
    "stand_conditions": (
        "Even-aged, densely stocked and thinned Rhizophora apiculata plantation; "
        "stand mean main stem"
    ),
    "measurement_protocol": "stand_mean_main_stem_dbh_at_1_3_m",
    "publication_title": (
        "Management and Utilization of Mangroves in Asia and the Pacific (Field Document 43)"
    ),
    "authors": ["Food and Agriculture Organization of the United Nations"],
    "publication_year": 1993,
    "source_url": "https://www.fao.org/4/AD559E/ad559e00.pdf#page=26",
    "source_location": "Table 7, printed page 20; supporting annual increments in Table 6",
    "validation_status": "reference_only_not_individual_tree_age",
    "known_limitations": [
        "The publication reports stand means, not an individual-tree age predictor.",
        "The relationship is from managed Vietnamese plantations and cannot be transferred "
        "to a natural mixed stand without local validation.",
        "Thinning and soil inundation class affect diameter growth.",
        "The report notes uncertainty about the identity of multi-stemmed trees in the "
        "source plantations.",
    ],
    "source_verification_status": "source_and_table_verified",
}


growth_model_registry = GrowthModelRegistry([CAN_GIO_REFERENCE_MODEL])


def with_presentation_age(
    dataset_id: str,
    tree: dict[str, Any],
    *,
    profile_id: str | None = None,
) -> dict[str, Any]:
    """Attach Site 001's illustrative growth scenario when the dataset or its profile matches."""
    if (
        (dataset_id != "site-001" and profile_id != "realsee_site_001_v3")
        or tree.get("lifecycle_status", "active") != "active"
    ):
        return tree

    measurements = tree.get("measurements", {})
    height = measurements.get("height", {})
    diameter = measurements.get("trunk_diameter", {})
    inputs = {}
    height_rate = 0.34
    diameter_rate = 0.95
    if tree.get("membership") and tree.get("validation_status") != "rejected":
        if height.get("status") == "lower_bound" and _usable_site_001_measurement(height):
            inputs["height_lower_bound"] = {
                "value_m": height["value_m"],
                "measured_at": height.get("measured_at"),
                "growth_years": height["value_m"] / height_rate,
            }
        if (
            diameter.get("status") == "experimental"
            and diameter.get("protocol") == "horizontal_trunk_diameter_at_recorded_elevation"
            and _usable_site_001_measurement(diameter)
            and (diameter.get("measurement_height_above_local_base_m") or 0) > 0
        ):
            diameter_cm = diameter["value_m"] * 100
            inputs["horizontal_trunk_diameter"] = {
                "value_cm": round(diameter_cm, 2),
                "section_height_m": diameter["measurement_height_above_local_base_m"],
                "measured_at": diameter.get("measured_at"),
                "growth_years": diameter_cm / diameter_rate,
            }
    if not inputs:
        return {
            **tree,
            "presentation_age": {
                "status": "unavailable",
                "value_years": None,
                "reason": "No usable height lower bound or trunk section.",
            },
        }
    years = max(item["growth_years"] for item in inputs.values())
    return {
        **tree,
        "presentation_age": {
            "status": "illustrative_unverified",
            "value_years": max(1, round(years)),
            "method": "Longest growth time implied by the available sizes at benchmark rates",
            "benchmark_height_m_per_year": height_rate,
            "benchmark_diameter_cm_per_year": diameter_rate,
            "outside_reference_age_range": not 11 <= years <= 16,
            "measurement_inputs": inputs,
            "source_url": "https://bjfsbd.org/wp-content/uploads/2023/08/vol.32-1-article-8-sp.pdf#page=5",
            "source_label": "Alam and Siddiqi (2012), Table 2",
            "limitations": (
                "Assumes constant growth using averages from 11–16-year-old Avicennia "
                "plantations in Bangladesh. Growth rates and species at Site 001 are "
                "unconfirmed. Scan heights may miss canopy, and trunk sections can sit "
                "above or below the diameter height in the study."
            ),
        },
    }


def _usable_site_001_measurement(record: dict[str, Any]) -> bool:
    value = record.get("value_m")
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
        and record.get("unit") == "m"
        and record.get("vertical_axis_index") == 2
        and record.get("vertical_direction_sign") == 1
        and record.get("source") == "full-resolution transformed E57 scan caches"
        and "historical_mixed_surfaces" not in (record.get("quality_flags") or [])
    )
