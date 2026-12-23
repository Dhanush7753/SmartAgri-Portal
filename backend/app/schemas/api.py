"""Typed HTTP request/response schemas. Source units are intentionally explicit."""
from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

class YieldRequest(InputModel):
    crop: str = Field(min_length=1, max_length=100, examples=["Rice"])
    year: int = Field(ge=1997, le=2100, examples=[2026])
    season: str = Field(min_length=1, max_length=100, examples=["Kharif"])
    state: str = Field(min_length=1, max_length=100, examples=["Karnataka"])
    area: float = Field(gt=0, le=1e10, description="Cultivation area in hectares (source-reported)", examples=[1000])
    annual_rainfall: float = Field(ge=0, le=1e5, description="Expected annual rainfall in mm", examples=[1200])

class RecommendationRequest(InputModel):
    N: float = Field(ge=0, le=10000, description="Nitrogen on dataset scale", examples=[90])
    P: float = Field(ge=0, le=10000, description="Phosphorus on dataset scale", examples=[42])
    K: float = Field(ge=0, le=10000, description="Potassium on dataset scale", examples=[43])
    temperature: float = Field(ge=-80, le=70, description="Temperature in degrees Celsius", examples=[25])
    humidity: float = Field(ge=0, le=100, examples=[82])
    ph: float = Field(ge=0, le=14, examples=[6.5])
    rainfall: float = Field(ge=0, le=1e5, description="Rainfall in mm as represented in the dataset", examples=[200])

class HealthResponse(BaseModel):
    status: str
    service: str
    phase: int
    inference_ready: bool
    models: list[str]

class HistoricPoint(BaseModel):
    year: int
    median_yield: float
    records: int

class HistoricalComparison(BaseModel):
    median_yield: float
    records: int
    first_year: int
    last_year: int
    trend: list[HistoricPoint]

class YieldResponse(BaseModel):
    crop: str
    state: str
    season: str
    year: int
    predicted_yield: float
    unit: str
    model: str
    model_task: str
    historical: HistoricalComparison | None
    warnings: list[str]

class TrainingRange(BaseModel):
    min: float
    median: float
    max: float

class RecommendedCrop(BaseModel):
    crop: str
    score: float = Field(ge=0,le=1)
    training_conditions: dict[str, TrainingRange]

class RecommendationResponse(BaseModel):
    recommendations: list[RecommendedCrop]
    model: str
    score_type: str
    warnings: list[str]

class CropsResponse(BaseModel):
    yield_crops: list[str]
    recommendation_crops: list[str]
    historical_crops: list[str]

class LocationsResponse(BaseModel):
    states: list[str]
    seasons: list[str]
    data_year_min: int
    data_year_max: int
    training_year_min: int
    training_year_max: int
    training_ranges: dict[str, dict[str, float]]
    crop_state_seasons: dict[str, list[str]]

class CountPoint(BaseModel):
    label: str
    records: int

class RegionPoint(BaseModel):
    label: str
    median_yield: float
    median_production: float
    records: int

class AnalyticsResponse(BaseModel):
    total_yield_records: int
    total_recommendation_records: int
    unique_crops: int
    unique_locations: int
    year_min: int
    year_max: int
    crop: str
    state: str | None
    season: str | None
    filtered_records: int
    unit: str
    trends: list[HistoricPoint]
    crops: list[CountPoint]
    state_coverage: list[CountPoint]
    season_coverage: list[CountPoint]
    regions: list[RegionPoint]
    seasons: list[RegionPoint]
    recommendation_balance: list[CountPoint]
    warnings: list[str]

class ModelResult(BaseModel):
    task: str
    selected_model: str
    model_kind: str
    validation_selection_metric: str
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    validation_all_models: dict[str, dict[str, Any]]
    test_all_models: dict[str, dict[str, Any]]
    split_counts: dict[str, int]
    limits: str

class PerformanceResponse(BaseModel):
    models: list[ModelResult]
    note: str
