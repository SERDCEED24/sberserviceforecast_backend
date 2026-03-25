from datetime import date, datetime
from enum import Enum
from typing import Generic, List, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PaginationParams(BaseModel):
    page: int = Field(default=1, ge=1)
    size: int = Field(default=20, ge=1, le=100)


class PaginatedMeta(BaseModel):
    page: int
    size: int
    total: int
    pages: int


T = TypeVar("T")


class PaginatedResponse(BaseModel, Generic[T]):
    items: List[T]
    meta: PaginatedMeta


class LocationBase(BaseModel):
    city_name: str = Field(min_length=1, max_length=255)


class LocationCreate(LocationBase):
    pass


class LocationUpdate(LocationBase):
    pass


class LocationRead(LocationBase):
    model_config = ConfigDict(from_attributes=True)

    id: int


class ServiceTypeBase(BaseModel):
    service_name: str = Field(min_length=1, max_length=255)


class ServiceTypeCreate(ServiceTypeBase):
    pass


class ServiceTypeUpdate(ServiceTypeBase):
    pass


class ServiceTypeRead(ServiceTypeBase):
    model_config = ConfigDict(from_attributes=True)

    id: int


class RecordTypeBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class RecordTypeCreate(RecordTypeBase):
    pass


class RecordTypeUpdate(RecordTypeBase):
    pass


class RecordTypeRead(RecordTypeBase):
    model_config = ConfigDict(from_attributes=True)

    id: int


class LaborCostRecordBase(BaseModel):
    date: date
    ktr_value: float
    location_id: int
    service_id: int
    type_id: int


class LaborCostRecordCreate(LaborCostRecordBase):
    pass


class LaborCostRecordUpdate(LaborCostRecordBase):
    pass


class LaborCostRecordRead(LaborCostRecordBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    location_name: Optional[str] = None
    service_name: Optional[str] = None
    record_type_name: Optional[str] = None


class LaborCostRecordFilter(BaseModel):
    location_id: Optional[int] = None
    service_id: Optional[int] = None
    type_id: Optional[int] = None
    exact_date: Optional[date] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None


class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"


class LaborCostRecordSortBy(str, Enum):
    DATE = "date"
    KTR_VALUE = "ktr_value"
    ID = "id"
    LOCATION_NAME = "location_name"
    SERVICE_NAME = "service_name"
    RECORD_TYPE_NAME = "record_type_name"


class LaborCostRecordListQuery(BaseModel):
    page: int = Field(default=1, ge=1)
    size: int = Field(default=20, ge=1, le=100)
    location_id: Optional[int] = Field(default=None, ge=1)
    service_id: Optional[int] = Field(default=None, ge=1)
    type_id: Optional[int] = Field(default=None, ge=1)
    exact_date: Optional[date] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    search: Optional[str] = Field(default=None, max_length=255)
    sort_by: LaborCostRecordSortBy = LaborCostRecordSortBy.DATE
    sort_order: SortOrder = SortOrder.DESC

    @model_validator(mode="after")
    def validate_fields(self) -> "LaborCostRecordListQuery":
        if self.exact_date is not None and (self.date_from is not None or self.date_to is not None):
            raise ValueError("exact_date cannot be combined with date_from/date_to")
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be less than or equal to date_to")
        if self.search is not None:
            normalized = self.search.strip()
            self.search = normalized or None
        return self


class ImportResult(BaseModel):
    inserted: int
    skipped: int
    created_locations: int
    created_services: int


class ExportQuery(BaseModel):
    location_id: Optional[int] = None
    service_id: Optional[int] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    include_fact: bool = True
    include_forecast: bool = True


class ForecastRunMode(str, Enum):
    FUTURE = "future"
    BACKTEST = "backtest"
    COMBINED = "combined"


class ForecastModelType(str, Enum):
    LINEAR_REGRESSION = "linear_regression"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"


class AnalyticsMode(str, Enum):
    STORED_FORECAST = "stored_forecast"
    BACKTEST = "backtest"
    COMBINED = "combined"


class SeriesSource(str, Enum):
    FACT = "fact"
    FORECAST = "forecast"
    BOTH = "both"


class ForecastRequest(BaseModel):
    location_id: int
    service_id: int
    months_ahead: int = Field(default=6, ge=1, le=36)
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    mode: ForecastRunMode = ForecastRunMode.FUTURE
    model: ForecastModelType = ForecastModelType.LINEAR_REGRESSION

    @model_validator(mode="after")
    def validate_dates(self) -> "ForecastRequest":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be less than or equal to date_to")
        return self


class ForecastRecord(BaseModel):
    date: date
    ktr: float


class SeriesPoint(BaseModel):
    date: date
    fact_ktr: Optional[float] = None
    forecast_ktr: Optional[float] = None
    is_future: bool
    source: SeriesSource


class MetricsResponse(BaseModel):
    mae: Optional[float] = None
    mape: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    overlap_points: int


class AnalyticsMeta(BaseModel):
    location_id: int
    service_id: int
    model_name: str
    forecast_horizon_months: int
    generated_at: datetime


class AnalyticsSeriesRequest(BaseModel):
    location_id: int
    service_id: int
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    forecast_horizon_months: int = Field(default=6, ge=1, le=36)
    include_fact: bool = True
    include_forecast: bool = True
    mode: AnalyticsMode = AnalyticsMode.COMBINED
    model: ForecastModelType = ForecastModelType.LINEAR_REGRESSION

    @model_validator(mode="after")
    def validate_fields(self) -> "AnalyticsSeriesRequest":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be less than or equal to date_to")
        if not self.include_fact and not self.include_forecast:
            raise ValueError("At least one series must be included")
        return self


class AnalyticsSeriesResponse(BaseModel):
    series: List[SeriesPoint]
    metrics: MetricsResponse
    meta: AnalyticsMeta


class ForecastPersistenceInfo(BaseModel):
    created: List[ForecastRecord]
    skipped_existing: int
    persisted: bool


class ForecastRunResponse(BaseModel):
    series: List[SeriesPoint]
    metrics: MetricsResponse
    meta: AnalyticsMeta
    persistence: ForecastPersistenceInfo
