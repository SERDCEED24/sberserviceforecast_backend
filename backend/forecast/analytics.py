from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sqlalchemy import and_
from sqlalchemy.orm import Session

from backend.db.models import LaborCostRecord, RecordType
from backend.db.record_types import RECORD_TYPE_DB_NAME, RecordTypeCode
from backend.schemas import (
    AnalyticsMeta,
    AnalyticsMode,
    AnalyticsSeriesRequest,
    AnalyticsSeriesResponse,
    ForecastModelType,
    ForecastPersistenceInfo,
    ForecastRecord,
    ForecastRequest,
    ForecastRunMode,
    ForecastRunResponse,
    MetricsResponse,
    SeriesPoint,
    SeriesSource,
)

MODEL_NAME_BY_TYPE = {
    ForecastModelType.LINEAR_REGRESSION: "linear_regression_calendar_lags_v2",
    ForecastModelType.RANDOM_FOREST: "random_forest_calendar_lags_v1",
    ForecastModelType.GRADIENT_BOOSTING: "gradient_boosting_calendar_lags_v1",
}
FALLBACK_MODEL_NAME = "linear_regression_time_ordinal_v1"
ROLLING_WINDOWS = (3, 7)
MIN_ADVANCED_TRAIN_ROWS = 3


@dataclass
class DateRange:
    date_from: date
    date_to: date


@dataclass
class FittedForecastModel:
    estimator: object
    model_type: ForecastModelType
    model_name: str
    use_advanced_features: bool


def _add_months(base: date, months: int) -> date:
    month_idx = base.month - 1 + months
    year = base.year + month_idx // 12
    month = month_idx % 12 + 1
    month_lengths = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day = min(base.day, month_lengths[month - 1])
    return date(year, month, day)


def _iter_days(date_from: date, date_to: date) -> Iterable[date]:
    current = date_from
    while current <= date_to:
        yield current
        current += timedelta(days=1)


class ForecastEngine:
    def __init__(self, db: Session):
        self.db = db

    def _get_or_create_record_type(self, code: RecordTypeCode) -> RecordType:
        db_name = RECORD_TYPE_DB_NAME[code]
        record_type = self.db.query(RecordType).filter(RecordType.name == db_name).first()
        if record_type is None:
            record_type = RecordType(name=db_name)
            self.db.add(record_type)
            self.db.flush()
        return record_type

    def _get_type_ids(self) -> Dict[RecordTypeCode, int]:
        return {
            RecordTypeCode.FACT: self._get_or_create_record_type(RecordTypeCode.FACT).id,
            RecordTypeCode.FORECAST: self._get_or_create_record_type(RecordTypeCode.FORECAST).id,
        }

    def _load_records(
        self,
        location_id: int,
        service_id: int,
        type_id: int,
        date_from: Optional[date] = None,
        date_to: Optional[date] = None,
    ) -> List[Tuple[date, float]]:
        filters = [
            LaborCostRecord.location_id == location_id,
            LaborCostRecord.service_id == service_id,
            LaborCostRecord.type_id == type_id,
        ]
        if date_from is not None:
            filters.append(LaborCostRecord.date >= date_from)
        if date_to is not None:
            filters.append(LaborCostRecord.date <= date_to)

        rows = (
            self.db.query(LaborCostRecord.date, LaborCostRecord.ktr_value)
            .filter(and_(*filters))
            .order_by(LaborCostRecord.date.asc())
            .all()
        )
        return [(row.date, float(row.ktr_value)) for row in rows]

    @staticmethod
    def _to_map(rows: Iterable[Tuple[date, float]]) -> Dict[date, float]:
        return {point_date: round(point_value, 4) for point_date, point_value in rows}

    @staticmethod
    def _fit_linear_time_model(points: List[Tuple[date, float]]) -> LinearRegression:
        if len(points) < 2:
            raise ValueError("Insufficient data for forecasting. At least 2 factual points are required.")

        x_values = np.array([item_date.toordinal() for item_date, _ in points], dtype=np.int64).reshape(-1, 1)
        y_values = np.array([item_value for _, item_value in points], dtype=np.float64)
        model = LinearRegression()
        model.fit(x_values, y_values)
        return model

    @staticmethod
    def _get_season(item_date: date) -> int:
        return (item_date.month - 1) // 3

    @staticmethod
    def _history_pairs_before(history_map: Dict[date, float], target_date: date) -> List[Tuple[date, float]]:
        return sorted(
            ((item_date, item_value) for item_date, item_value in history_map.items() if item_date < target_date),
            key=lambda item: item[0],
        )

    def _get_lag_value(self, history_map: Dict[date, float], target_date: date, lag_days: int) -> Optional[float]:
        cutoff_date = target_date - timedelta(days=lag_days)
        eligible_pairs = self._history_pairs_before(history_map, cutoff_date + timedelta(days=1))
        if not eligible_pairs:
            return None
        return float(eligible_pairs[-1][1])

    def _get_rolling_mean(self, history_map: Dict[date, float], target_date: date, window_days: int) -> Optional[float]:
        window_start = target_date - timedelta(days=window_days)
        values = [
            item_value
            for item_date, item_value in self._history_pairs_before(history_map, target_date)
            if window_start <= item_date < target_date
        ]
        if values:
            return float(np.mean(values))

        historical_values = [item_value for _, item_value in self._history_pairs_before(history_map, target_date)]
        if historical_values:
            return float(np.mean(historical_values[-window_days:]))
        return None

    def _build_feature_vector(self, target_date: date, history_map: Dict[date, float]) -> Optional[np.ndarray]:
        history_pairs = self._history_pairs_before(history_map, target_date)
        if len(history_pairs) < 2:
            return None

        last_known_value = float(history_pairs[-1][1])
        lag_1 = self._get_lag_value(history_map, target_date, 1) or last_known_value
        lag_7 = self._get_lag_value(history_map, target_date, 7) or lag_1
        rolling_3 = self._get_rolling_mean(history_map, target_date, ROLLING_WINDOWS[0]) or lag_1
        rolling_7 = self._get_rolling_mean(history_map, target_date, ROLLING_WINDOWS[1]) or rolling_3

        return np.array(
            [
                float(target_date.toordinal()),
                float(target_date.weekday()),
                1.0 if target_date.weekday() >= 5 else 0.0,
                float(target_date.month),
                float(self._get_season(target_date)),
                lag_1,
                lag_7,
                rolling_3,
                rolling_7,
            ],
            dtype=np.float64,
        )

    def _prepare_training_dataset(self, points: List[Tuple[date, float]]) -> Tuple[np.ndarray, np.ndarray]:
        history_map: Dict[date, float] = {}
        x_rows: List[np.ndarray] = []
        y_rows: List[float] = []

        for point_date, point_value in points:
            features = self._build_feature_vector(point_date, history_map)
            if features is not None:
                x_rows.append(features)
                y_rows.append(float(point_value))
            history_map[point_date] = float(point_value)

        if not x_rows:
            return np.empty((0, 0), dtype=np.float64), np.empty((0,), dtype=np.float64)
        return np.vstack(x_rows), np.array(y_rows, dtype=np.float64)

    @staticmethod
    def _create_estimator(model_type: ForecastModelType):
        if model_type == ForecastModelType.RANDOM_FOREST:
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )
        if model_type == ForecastModelType.GRADIENT_BOOSTING:
            return GradientBoostingRegressor(random_state=42)
        return LinearRegression()

    def _fit_model(self, points: List[Tuple[date, float]], model_type: ForecastModelType) -> FittedForecastModel:
        x_values, y_values = self._prepare_training_dataset(points)
        if x_values.shape[0] >= MIN_ADVANCED_TRAIN_ROWS:
            estimator = self._create_estimator(model_type)
            estimator.fit(x_values, y_values)
            return FittedForecastModel(
                estimator=estimator,
                model_type=model_type,
                model_name=MODEL_NAME_BY_TYPE[model_type],
                use_advanced_features=True,
            )

        linear_model = self._fit_linear_time_model(points)
        return FittedForecastModel(
            estimator=linear_model,
            model_type=ForecastModelType.LINEAR_REGRESSION,
            model_name=FALLBACK_MODEL_NAME,
            use_advanced_features=False,
        )

    def _predict_value(
        self,
        fitted_model: FittedForecastModel,
        target_date: date,
        history_map: Dict[date, float],
    ) -> float:
        if fitted_model.use_advanced_features:
            features = self._build_feature_vector(target_date, history_map)
            if features is not None:
                prediction = fitted_model.estimator.predict(features.reshape(1, -1))[0]
                return round(float(prediction), 4)

        prediction = fitted_model.estimator.predict(np.array([[target_date.toordinal()]], dtype=np.int64))[0]
        return round(float(prediction), 4)

    def _build_backtest_map(
        self,
        facts_all: List[Tuple[date, float]],
        date_from: date,
        date_to: date,
        model_type: ForecastModelType,
    ) -> Dict[date, float]:
        result: Dict[date, float] = {}
        fitted_model = self._fit_model(facts_all, model_type)
        history_map = {item_date: item_value for item_date, item_value in facts_all}

        for target_date in _iter_days(date_from, date_to):
            if len(self._history_pairs_before(history_map, target_date)) < 2:
                continue
            result[target_date] = self._predict_value(fitted_model, target_date, history_map)

        return result

    def _build_future_map(
        self,
        facts_all: List[Tuple[date, float]],
        months_ahead: int,
        date_from: Optional[date] = None,
        date_to: Optional[date] = None,
        model_type: ForecastModelType = ForecastModelType.LINEAR_REGRESSION,
    ) -> Dict[date, float]:
        fitted_model = self._fit_model(facts_all, model_type)
        last_fact_date = facts_all[-1][0]
        history_map = {item_date: item_value for item_date, item_value in facts_all}

        start_date = max(last_fact_date + timedelta(days=1), date_from or (last_fact_date + timedelta(days=1)))
        end_date = date_to or _add_months(last_fact_date, months_ahead)
        if start_date > end_date:
            return {}

        result: Dict[date, float] = {}
        for item_date in _iter_days(start_date, end_date):
            prediction = self._predict_value(fitted_model, item_date, history_map)
            result[item_date] = prediction
            history_map[item_date] = prediction

        return result

    @staticmethod
    def _coerce_model_name(model_type: ForecastModelType) -> str:
        return MODEL_NAME_BY_TYPE.get(model_type, FALLBACK_MODEL_NAME)

    def _persist_forecast_map(
        self,
        forecast_map: Dict[date, float],
        location_id: int,
        service_id: int,
        forecast_type_id: int,
    ) -> ForecastPersistenceInfo:
        created: List[ForecastRecord] = []
        overwritten_existing = 0

        for forecast_date, forecast_value in sorted(forecast_map.items(), key=lambda item: item[0]):
            existing = self.db.query(LaborCostRecord).filter(
                LaborCostRecord.date == forecast_date,
                LaborCostRecord.location_id == location_id,
                LaborCostRecord.service_id == service_id,
                LaborCostRecord.type_id == forecast_type_id,
            ).first()

            if existing is not None:
                existing.ktr_value = forecast_value
                overwritten_existing += 1
                continue

            self.db.add(
                LaborCostRecord(
                    date=forecast_date,
                    ktr_value=forecast_value,
                    location_id=location_id,
                    service_id=service_id,
                    type_id=forecast_type_id,
                )
            )
            created.append(ForecastRecord(date=forecast_date, ktr=forecast_value))

        self.db.commit()
        return ForecastPersistenceInfo(created=created, skipped_existing=overwritten_existing, persisted=True)

    @staticmethod
    def _filter_map_by_range(source_map: Dict[date, float], date_range: DateRange) -> Dict[date, float]:
        return {
            item_date: item_value
            for item_date, item_value in source_map.items()
            if date_range.date_from <= item_date <= date_range.date_to
        }

    @staticmethod
    def _calculate_metrics(
        fact_map: Dict[date, float],
        forecast_map: Dict[date, float],
    ) -> MetricsResponse:
        overlap_dates = sorted(set(fact_map).intersection(set(forecast_map)))
        if not overlap_dates:
            return MetricsResponse(overlap_points=0)

        y_true = np.array([fact_map[item_date] for item_date in overlap_dates], dtype=np.float64)
        y_pred = np.array([forecast_map[item_date] for item_date in overlap_dates], dtype=np.float64)

        errors = y_pred - y_true
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))

        non_zero_mask = y_true != 0
        if np.any(non_zero_mask):
            mape = float(np.mean(np.abs(errors[non_zero_mask] / y_true[non_zero_mask])) * 100.0)
        else:
            mape = None

        if len(y_true) >= 2:
            ss_res = float(np.sum(np.square(y_true - y_pred)))
            ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
            r2 = None if ss_tot == 0 else 1.0 - ss_res / ss_tot
        else:
            r2 = None

        return MetricsResponse(
            mae=round(mae, 6),
            mape=None if mape is None else round(mape, 6),
            rmse=round(rmse, 6),
            r2=None if r2 is None else round(float(r2), 6),
            overlap_points=len(overlap_dates),
        )

    @staticmethod
    def _normalize_series(
        fact_map: Dict[date, float],
        forecast_map: Dict[date, float],
        include_fact: bool,
        include_forecast: bool,
        last_fact_date: date,
    ) -> List[SeriesPoint]:
        series: List[SeriesPoint] = []
        all_dates = sorted(set(fact_map).union(set(forecast_map)))

        for item_date in all_dates:
            fact_value = fact_map.get(item_date) if include_fact else None
            forecast_value = forecast_map.get(item_date) if include_forecast else None

            if fact_value is None and forecast_value is None:
                continue

            if fact_value is not None and forecast_value is not None:
                source = SeriesSource.BOTH
            elif fact_value is not None:
                source = SeriesSource.FACT
            else:
                source = SeriesSource.FORECAST

            series.append(
                SeriesPoint(
                    date=item_date,
                    fact_ktr=fact_value,
                    forecast_ktr=forecast_value,
                    is_future=item_date > last_fact_date,
                    source=source,
                )
            )

        return series

    def _resolve_analytics_range(
        self,
        request: AnalyticsSeriesRequest,
        fact_rows: List[Tuple[date, float]],
        forecast_type_id: int,
    ) -> DateRange:
        if not fact_rows:
            raise ValueError("No factual data found for selected location_id and service_id.")

        fact_min = fact_rows[0][0]
        fact_max = fact_rows[-1][0]
        date_from = request.date_from or fact_min

        if request.date_to is not None:
            date_to = request.date_to
        elif request.mode == AnalyticsMode.BACKTEST:
            date_to = fact_max
        elif request.mode == AnalyticsMode.STORED_FORECAST:
            latest_forecast = self._load_records(
                location_id=request.location_id,
                service_id=request.service_id,
                type_id=forecast_type_id,
            )
            forecast_max = latest_forecast[-1][0] if latest_forecast else fact_max
            date_to = max(fact_max, forecast_max)
        else:
            date_to = max(fact_max, date.today())

        if date_from > date_to:
            raise ValueError("date_from must be less than or equal to date_to")

        return DateRange(date_from=date_from, date_to=date_to)

    def _resolve_run_range(self, request: ForecastRequest, fact_rows: List[Tuple[date, float]]) -> DateRange:
        if not fact_rows:
            raise ValueError("No factual data found for selected location_id and service_id.")

        fact_min = fact_rows[0][0]
        fact_max = fact_rows[-1][0]

        if request.date_from is not None:
            date_from = request.date_from
        elif request.mode == ForecastRunMode.FUTURE:
            date_from = _add_months(fact_max, 1)
        else:
            date_from = fact_min

        if request.date_to is not None:
            date_to = request.date_to
        elif request.mode == ForecastRunMode.BACKTEST:
            date_to = fact_max
        else:
            date_to = max(fact_max, date.today())

        if date_from > date_to:
            raise ValueError("date_from must be less than or equal to date_to")

        return DateRange(date_from=date_from, date_to=date_to)

    def get_stored_series(
        self,
        location_id: int,
        service_id: int,
        date_from: Optional[date],
        date_to: Optional[date],
        include_fact: bool,
        include_forecast: bool,
        forecast_horizon_months: int,
    ) -> AnalyticsSeriesResponse:
        request = AnalyticsSeriesRequest(
            location_id=location_id,
            service_id=service_id,
            date_from=date_from,
            date_to=date_to,
            forecast_horizon_months=forecast_horizon_months,
            include_fact=include_fact,
            include_forecast=include_forecast,
            mode=AnalyticsMode.STORED_FORECAST,
            model=ForecastModelType.LINEAR_REGRESSION,
        )
        return self.build_analytics_series(request)

    def build_analytics_series(self, request: AnalyticsSeriesRequest) -> AnalyticsSeriesResponse:
        type_ids = self._get_type_ids()
        fact_rows_all = self._load_records(
            location_id=request.location_id,
            service_id=request.service_id,
            type_id=type_ids[RecordTypeCode.FACT],
        )
        if len(fact_rows_all) < 2:
            raise ValueError("Insufficient data for forecasting. At least 2 factual points are required.")

        date_range = self._resolve_analytics_range(request, fact_rows_all, type_ids[RecordTypeCode.FORECAST])
        fact_map = self._filter_map_by_range(self._to_map(fact_rows_all), date_range)

        if request.mode == AnalyticsMode.STORED_FORECAST:
            stored_rows = self._load_records(
                location_id=request.location_id,
                service_id=request.service_id,
                type_id=type_ids[RecordTypeCode.FORECAST],
                date_from=date_range.date_from,
                date_to=date_range.date_to,
            )
            forecast_map = self._to_map(stored_rows)
        elif request.mode == AnalyticsMode.BACKTEST:
            forecast_map = self._build_backtest_map(
                facts_all=fact_rows_all,
                date_from=date_range.date_from,
                date_to=min(date_range.date_to, fact_rows_all[-1][0]),
                model_type=request.model,
            )
        else:
            backtest_map = self._build_backtest_map(
                facts_all=fact_rows_all,
                date_from=date_range.date_from,
                date_to=min(date_range.date_to, fact_rows_all[-1][0]),
                model_type=request.model,
            )
            future_map = self._build_future_map(
                facts_all=fact_rows_all,
                months_ahead=request.forecast_horizon_months,
                date_from=date_range.date_from,
                date_to=date_range.date_to,
                model_type=request.model,
            )
            forecast_map = {**backtest_map, **future_map}

        if request.mode != AnalyticsMode.STORED_FORECAST and forecast_map:
            self._persist_forecast_map(
                forecast_map=forecast_map,
                location_id=request.location_id,
                service_id=request.service_id,
                forecast_type_id=type_ids[RecordTypeCode.FORECAST],
            )

        metrics = self._calculate_metrics(
            fact_map=fact_map if request.include_fact else {},
            forecast_map=forecast_map if request.include_forecast else {},
        )
        series = self._normalize_series(
            fact_map=fact_map,
            forecast_map=forecast_map,
            include_fact=request.include_fact,
            include_forecast=request.include_forecast,
            last_fact_date=fact_rows_all[-1][0],
        )

        return AnalyticsSeriesResponse(
            series=series,
            metrics=metrics,
            meta=AnalyticsMeta(
                location_id=request.location_id,
                service_id=request.service_id,
                model_name=self._coerce_model_name(request.model),
                forecast_horizon_months=request.forecast_horizon_months,
                generated_at=datetime.utcnow(),
            ),
        )

    def run_forecast(self, request: ForecastRequest) -> ForecastRunResponse:
        type_ids = self._get_type_ids()
        fact_rows_all = self._load_records(
            location_id=request.location_id,
            service_id=request.service_id,
            type_id=type_ids[RecordTypeCode.FACT],
        )
        if len(fact_rows_all) < 2:
            raise ValueError("Insufficient data for forecasting. At least 2 factual points are required.")

        date_range = self._resolve_run_range(request, fact_rows_all)
        fact_map = self._filter_map_by_range(self._to_map(fact_rows_all), date_range)
        created = ForecastPersistenceInfo(created=[], skipped_existing=0, persisted=False)

        if request.mode == ForecastRunMode.FUTURE:
            forecast_map = self._build_future_map(
                facts_all=fact_rows_all,
                months_ahead=request.months_ahead,
                date_from=date_range.date_from,
                date_to=date_range.date_to,
                model_type=request.model,
            )
        elif request.mode == ForecastRunMode.BACKTEST:
            forecast_map = self._build_backtest_map(
                facts_all=fact_rows_all,
                date_from=date_range.date_from,
                date_to=min(date_range.date_to, fact_rows_all[-1][0]),
                model_type=request.model,
            )
        else:
            backtest_map = self._build_backtest_map(
                facts_all=fact_rows_all,
                date_from=date_range.date_from,
                date_to=min(date_range.date_to, fact_rows_all[-1][0]),
                model_type=request.model,
            )
            future_map = self._build_future_map(
                facts_all=fact_rows_all,
                months_ahead=request.months_ahead,
                date_from=date_range.date_from,
                date_to=date_range.date_to,
                model_type=request.model,
            )
            forecast_map = {**backtest_map, **future_map}

        if forecast_map:
            created = self._persist_forecast_map(
                forecast_map=forecast_map,
                location_id=request.location_id,
                service_id=request.service_id,
                forecast_type_id=type_ids[RecordTypeCode.FORECAST],
            )

        metrics = self._calculate_metrics(fact_map=fact_map, forecast_map=forecast_map)
        series = self._normalize_series(
            fact_map=fact_map,
            forecast_map=forecast_map,
            include_fact=True,
            include_forecast=True,
            last_fact_date=fact_rows_all[-1][0],
        )

        return ForecastRunResponse(
            series=series,
            metrics=metrics,
            meta=AnalyticsMeta(
                location_id=request.location_id,
                service_id=request.service_id,
                model_name=self._coerce_model_name(request.model),
                forecast_horizon_months=request.months_ahead,
                generated_at=datetime.utcnow(),
            ),
            persistence=created,
        )

    def get_forecast(self, location_id: int, service_id: int, months_ahead: int = 6) -> dict:
        legacy_request = ForecastRequest(
            location_id=location_id,
            service_id=service_id,
            months_ahead=months_ahead,
            mode=ForecastRunMode.FUTURE,
        )
        result = self.run_forecast(legacy_request)
        return {
            "created": result.persistence.created,
            "skipped_existing": result.persistence.skipped_existing,
        }
