from datetime import date
from io import BytesIO
from math import ceil
from typing import Any, Optional, Type

from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.data.exporter import export_to_excel_bytes
from backend.data.importer import process_excel_bytes
from backend.db.database import Base, SessionLocal, engine, get_db
from backend.db.models import LaborCostRecord, Location, RecordType, ServiceType
from backend.db.record_types import RECORD_TYPE_DB_NAME
from backend.forecast.analytics import ForecastEngine
from backend.services.labor_cost_records import LaborCostRecordQueryService
from backend.schemas import (
    AnalyticsSeriesRequest,
    AnalyticsSeriesResponse,
    ForecastRequest,
    ForecastRunResponse,
    ImportResult,
    LaborCostRecordCreate,
    LaborCostRecordListQuery,
    LaborCostRecordRead,
    LaborCostRecordSortBy,
    LaborCostRecordUpdate,
    LocationCreate,
    LocationRead,
    LocationUpdate,
    PaginatedMeta,
    PaginatedResponse,
    RecordTypeCreate,
    RecordTypeRead,
    RecordTypeUpdate,
    SortOrder,
    ServiceTypeCreate,
    ServiceTypeRead,
    ServiceTypeUpdate,
)


app = FastAPI(title="Sber Service Forecast API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def ensure_seed_data(db: Session) -> None:
    for record_type_name in RECORD_TYPE_DB_NAME.values():
        exists = db.query(RecordType.id).filter(RecordType.name == record_type_name).first()
        if exists is None:
            db.add(RecordType(name=record_type_name))
    db.commit()


def ensure_labor_cost_indexes(db: Session) -> None:
    statements = [
        """
        CREATE INDEX IF NOT EXISTS ix_labor_cost_records_date_id_desc
        ON labor_cost_records (date DESC, id DESC)
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_labor_cost_records_location_service_type_date
        ON labor_cost_records (location_id, service_id, type_id, date)
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_labor_cost_records_location_date
        ON labor_cost_records (location_id, date)
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_labor_cost_records_service_date
        ON labor_cost_records (service_id, date)
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_labor_cost_records_type_date
        ON labor_cost_records (type_id, date)
        """,
    ]
    for statement in statements:
        db.execute(text(statement))
    db.commit()


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ensure_seed_data(db)
        ensure_labor_cost_indexes(db)
    finally:
        db.close()


def build_paginated_response(items: list[Any], total: int, page: int, size: int) -> dict:
    pages = ceil(total / size) if total else 0
    return {
        "items": items,
        "meta": PaginatedMeta(page=page, size=size, total=total, pages=pages),
    }


def get_pagination(page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100)) -> tuple[int, int]:
    return page, size


def get_labor_cost_record_list_query(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    location_id: Optional[int] = Query(None, ge=1),
    service_id: Optional[int] = Query(None, ge=1),
    type_id: Optional[int] = Query(None, ge=1),
    exact_date: Optional[date] = Query(None),
    date_from: Optional[date] = Query(None),
    date_to: Optional[date] = Query(None),
    search: Optional[str] = Query(None, max_length=255),
    sort_by: LaborCostRecordSortBy = Query(LaborCostRecordSortBy.DATE),
    sort_order: SortOrder = Query(SortOrder.DESC),
) -> LaborCostRecordListQuery:
    try:
        return LaborCostRecordListQuery(
            page=page,
            size=size,
            location_id=location_id,
            service_id=service_id,
            type_id=type_id,
            exact_date=exact_date,
            date_from=date_from,
            date_to=date_to,
            search=search,
            sort_by=sort_by,
            sort_order=sort_order,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


def commit_or_409(db: Session, message: str) -> None:
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=message)


def get_entity_or_404(db: Session, model: Type[Any], entity_id: int) -> Any:
    entity = db.query(model).filter(model.id == entity_id).first()
    if entity is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{model.__name__} not found")
    return entity


def ensure_labor_references(db: Session, location_id: int, service_id: int, type_id: int) -> None:
    if db.query(Location.id).filter(Location.id == location_id).first() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Location not found")
    if db.query(ServiceType.id).filter(ServiceType.id == service_id).first() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ServiceType not found")
    if db.query(RecordType.id).filter(RecordType.id == type_id).first() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="RecordType not found")


def ensure_location_and_service(db: Session, location_id: int, service_id: int) -> None:
    if db.query(Location.id).filter(Location.id == location_id).first() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Location not found")
    if db.query(ServiceType.id).filter(ServiceType.id == service_id).first() is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ServiceType not found")


def get_labor_record_payload(db: Session, record_id: int) -> dict:
    row = db.query(
        LaborCostRecord.id.label("id"),
        LaborCostRecord.date.label("date"),
        LaborCostRecord.ktr_value.label("ktr_value"),
        LaborCostRecord.location_id.label("location_id"),
        LaborCostRecord.service_id.label("service_id"),
        LaborCostRecord.type_id.label("type_id"),
        Location.city_name.label("location_name"),
        ServiceType.service_name.label("service_name"),
        RecordType.name.label("record_type_name"),
    ).join(Location, Location.id == LaborCostRecord.location_id).join(
        ServiceType, ServiceType.id == LaborCostRecord.service_id
    ).join(
        RecordType, RecordType.id == LaborCostRecord.type_id
    ).filter(
        LaborCostRecord.id == record_id
    ).first()

    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="LaborCostRecord not found")
    return dict(row._mapping)


@app.get("/")
def read_root() -> dict:
    return {"message": "Sber Service Forecast API"}


@app.get("/locations", response_model=PaginatedResponse[LocationRead])
def list_locations(
    pagination: tuple[int, int] = Depends(get_pagination),
    db: Session = Depends(get_db),
) -> dict:
    page, size = pagination
    query = db.query(Location).order_by(Location.id)
    total = query.count()
    items = query.offset((page - 1) * size).limit(size).all()
    return build_paginated_response(items, total, page, size)


@app.post("/locations", response_model=LocationRead, status_code=status.HTTP_201_CREATED)
def create_location(payload: LocationCreate, db: Session = Depends(get_db)) -> Location:
    entity = Location(city_name=payload.city_name.strip())
    db.add(entity)
    commit_or_409(db, "Location with this city_name already exists")
    db.refresh(entity)
    return entity


@app.get("/locations/{location_id}", response_model=LocationRead)
def get_location(location_id: int, db: Session = Depends(get_db)) -> Location:
    return get_entity_or_404(db, Location, location_id)


@app.put("/locations/{location_id}", response_model=LocationRead)
def update_location(location_id: int, payload: LocationUpdate, db: Session = Depends(get_db)) -> Location:
    entity = get_entity_or_404(db, Location, location_id)
    entity.city_name = payload.city_name.strip()
    commit_or_409(db, "Location with this city_name already exists")
    db.refresh(entity)
    return entity


@app.delete("/locations/{location_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_location(location_id: int, db: Session = Depends(get_db)) -> Response:
    entity = get_entity_or_404(db, Location, location_id)
    db.delete(entity)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/service-types", response_model=PaginatedResponse[ServiceTypeRead])
def list_service_types(
    pagination: tuple[int, int] = Depends(get_pagination),
    db: Session = Depends(get_db),
) -> dict:
    page, size = pagination
    query = db.query(ServiceType).order_by(ServiceType.id)
    total = query.count()
    items = query.offset((page - 1) * size).limit(size).all()
    return build_paginated_response(items, total, page, size)


@app.post("/service-types", response_model=ServiceTypeRead, status_code=status.HTTP_201_CREATED)
def create_service_type(payload: ServiceTypeCreate, db: Session = Depends(get_db)) -> ServiceType:
    entity = ServiceType(service_name=payload.service_name.strip())
    db.add(entity)
    commit_or_409(db, "ServiceType with this service_name already exists")
    db.refresh(entity)
    return entity


@app.get("/service-types/{service_type_id}", response_model=ServiceTypeRead)
def get_service_type(service_type_id: int, db: Session = Depends(get_db)) -> ServiceType:
    return get_entity_or_404(db, ServiceType, service_type_id)


@app.put("/service-types/{service_type_id}", response_model=ServiceTypeRead)
def update_service_type(
    service_type_id: int,
    payload: ServiceTypeUpdate,
    db: Session = Depends(get_db),
) -> ServiceType:
    entity = get_entity_or_404(db, ServiceType, service_type_id)
    entity.service_name = payload.service_name.strip()
    commit_or_409(db, "ServiceType with this service_name already exists")
    db.refresh(entity)
    return entity


@app.delete("/service-types/{service_type_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_service_type(service_type_id: int, db: Session = Depends(get_db)) -> Response:
    entity = get_entity_or_404(db, ServiceType, service_type_id)
    db.delete(entity)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/record-types", response_model=PaginatedResponse[RecordTypeRead])
def list_record_types(
    pagination: tuple[int, int] = Depends(get_pagination),
    db: Session = Depends(get_db),
) -> dict:
    page, size = pagination
    query = db.query(RecordType).order_by(RecordType.id)
    total = query.count()
    items = query.offset((page - 1) * size).limit(size).all()
    return build_paginated_response(items, total, page, size)


@app.post("/record-types", response_model=RecordTypeRead, status_code=status.HTTP_201_CREATED)
def create_record_type(payload: RecordTypeCreate, db: Session = Depends(get_db)) -> RecordType:
    entity = RecordType(name=payload.name.strip())
    db.add(entity)
    commit_or_409(db, "RecordType with this name already exists")
    db.refresh(entity)
    return entity


@app.get("/record-types/{record_type_id}", response_model=RecordTypeRead)
def get_record_type(record_type_id: int, db: Session = Depends(get_db)) -> RecordType:
    return get_entity_or_404(db, RecordType, record_type_id)


@app.put("/record-types/{record_type_id}", response_model=RecordTypeRead)
def update_record_type(
    record_type_id: int,
    payload: RecordTypeUpdate,
    db: Session = Depends(get_db),
) -> RecordType:
    entity = get_entity_or_404(db, RecordType, record_type_id)
    entity.name = payload.name.strip()
    commit_or_409(db, "RecordType with this name already exists")
    db.refresh(entity)
    return entity


@app.delete("/record-types/{record_type_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_record_type(record_type_id: int, db: Session = Depends(get_db)) -> Response:
    entity = get_entity_or_404(db, RecordType, record_type_id)
    db.delete(entity)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/labor-cost-records", response_model=PaginatedResponse[LaborCostRecordRead])
def list_labor_cost_records(
    params: LaborCostRecordListQuery = Depends(get_labor_cost_record_list_query),
    db: Session = Depends(get_db),
) -> dict:
    result = LaborCostRecordQueryService(db).list_records(params)
    return build_paginated_response(result.items, result.total, params.page, params.size)


@app.post("/labor-cost-records", response_model=LaborCostRecordRead, status_code=status.HTTP_201_CREATED)
def create_labor_cost_record(
    payload: LaborCostRecordCreate,
    db: Session = Depends(get_db),
) -> dict:
    ensure_labor_references(db, payload.location_id, payload.service_id, payload.type_id)
    entity = LaborCostRecord(**payload.model_dump())
    db.add(entity)
    commit_or_409(db, "LaborCostRecord with the same date/location/service/type already exists")
    db.refresh(entity)
    return get_labor_record_payload(db, entity.id)


@app.get("/labor-cost-records/export")
def export_labor_cost_records(
    location_id: Optional[int] = Query(None),
    service_id: Optional[int] = Query(None),
    start_date: Optional[date] = Query(None),
    end_date: Optional[date] = Query(None),
    include_fact: bool = Query(True),
    include_forecast: bool = Query(True),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    try:
        content = export_to_excel_bytes(
            db=db,
            location_id=location_id,
            service_id=service_id,
            start_date=start_date,
            end_date=end_date,
            include_fact=include_fact,
            include_forecast=include_forecast,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    file_name = "labor_cost_records_export.xlsx"
    return StreamingResponse(
        BytesIO(content),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
    )


@app.get("/labor-cost-records/{record_id}", response_model=LaborCostRecordRead)
def get_labor_cost_record(record_id: int, db: Session = Depends(get_db)) -> dict:
    return get_labor_record_payload(db, record_id)


@app.put("/labor-cost-records/{record_id}", response_model=LaborCostRecordRead)
def update_labor_cost_record(
    record_id: int,
    payload: LaborCostRecordUpdate,
    db: Session = Depends(get_db),
) -> dict:
    entity = get_entity_or_404(db, LaborCostRecord, record_id)
    ensure_labor_references(db, payload.location_id, payload.service_id, payload.type_id)

    for field, value in payload.model_dump().items():
        setattr(entity, field, value)

    commit_or_409(db, "LaborCostRecord with the same date/location/service/type already exists")
    db.refresh(entity)
    return get_labor_record_payload(db, entity.id)


@app.delete("/labor-cost-records/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_labor_cost_record(record_id: int, db: Session = Depends(get_db)) -> Response:
    entity = get_entity_or_404(db, LaborCostRecord, record_id)
    db.delete(entity)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/labor-cost-records/import", response_model=ImportResult, status_code=status.HTTP_201_CREATED)
async def import_labor_cost_records(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must have a name")
    if not file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only Excel files are supported")

    try:
        content = await file.read()
        return process_excel_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.post("/analytics/series", response_model=AnalyticsSeriesResponse)
def get_analytics_series(payload: AnalyticsSeriesRequest, db: Session = Depends(get_db)) -> AnalyticsSeriesResponse:
    ensure_location_and_service(db, payload.location_id, payload.service_id)
    try:
        return ForecastEngine(db).build_analytics_series(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.get("/analytics/stored-series", response_model=AnalyticsSeriesResponse)
def get_stored_analytics_series(
    location_id: int = Query(..., ge=1),
    service_id: int = Query(..., ge=1),
    date_from: Optional[date] = Query(None),
    date_to: Optional[date] = Query(None),
    include_fact: bool = Query(True),
    include_forecast: bool = Query(True),
    forecast_horizon_months: int = Query(6, ge=1, le=36),
    db: Session = Depends(get_db),
) -> AnalyticsSeriesResponse:
    ensure_location_and_service(db, location_id, service_id)
    if date_from and date_to and date_from > date_to:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="date_from must be less than or equal to date_to")
    if not include_fact and not include_forecast:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one series must be included")

    try:
        return ForecastEngine(db).get_stored_series(
            location_id=location_id,
            service_id=service_id,
            date_from=date_from,
            date_to=date_to,
            include_fact=include_fact,
            include_forecast=include_forecast,
            forecast_horizon_months=forecast_horizon_months,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.post("/forecast/run", response_model=ForecastRunResponse)
def run_forecast(payload: ForecastRequest, db: Session = Depends(get_db)) -> ForecastRunResponse:
    ensure_location_and_service(db, payload.location_id, payload.service_id)
    try:
        return ForecastEngine(db).run_forecast(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
