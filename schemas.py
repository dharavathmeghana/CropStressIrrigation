from pydantic import BaseModel, ConfigDict
from typing import Union


class FieldInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location_id: Union[str, int]

    soil_type: str
    bulk_density: float
    organic_matter_pct: float
    cation_exchange_capacity: float
    salinity_ec: float
    buffering_capacity: float
    soil_ph: float
    soil_moisture_pct: float
    soil_temp_c: float
    air_temp_c: float
    light_intensity_par: float

    moisture_regime: str
    thermal_regime: str

    nitrogen_ppm: float
    phosphorus_ppm: float
    potassium_ppm: float

    nutrient_balance: str
    plant_category: str

    moisture_limit_dry: float
    moisture_limit_wet: float
    ph_stress_flag: int


class MultipleFields(BaseModel):
    fields: list[FieldInput]


class PredictionResponse(BaseModel):
    location_id: Union[str, int]
    predicted_stress: int
    risk_score: float
    water_deficit: float
    priority_score: float
    priority_category: str


class RankingResponse(BaseModel):
    fields: list[dict]