from datetime import date
from io import BytesIO
from typing import Optional

import pandas as pd
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from backend.db.database import SessionLocal
from backend.db.models import LaborCostRecord, Location, RecordType, ServiceType
from backend.db.record_types import RECORD_TYPE_DB_NAME, RecordTypeCode


FACT_RECORD_TYPE = RECORD_TYPE_DB_NAME[RecordTypeCode.FACT]
FORECAST_RECORD_TYPE = RECORD_TYPE_DB_NAME[RecordTypeCode.FORECAST]


def _build_export_query(
    db: Session,
    location_id: Optional[int] = None,
    service_id: Optional[int] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    include_fact: bool = True,
    include_forecast: bool = True,
):
    query = db.query(
        LaborCostRecord.date.label("Дата"),
        LaborCostRecord.ktr_value.label("KTR"),
        Location.city_name.label("Город"),
        ServiceType.service_name.label("Тип сервиса"),
        RecordType.name.label("Тип записи"),
    ).join(Location, Location.id == LaborCostRecord.location_id).join(
        ServiceType, ServiceType.id == LaborCostRecord.service_id
    ).join(
        RecordType, RecordType.id == LaborCostRecord.type_id
    )

    filters = []
    if location_id is not None:
        filters.append(LaborCostRecord.location_id == location_id)
    if service_id is not None:
        filters.append(LaborCostRecord.service_id == service_id)
    if start_date is not None:
        filters.append(LaborCostRecord.date >= start_date)
    if end_date is not None:
        filters.append(LaborCostRecord.date <= end_date)

    type_filters = []
    if include_fact:
        type_filters.append(RecordType.name == FACT_RECORD_TYPE)
    if include_forecast:
        type_filters.append(RecordType.name == FORECAST_RECORD_TYPE)

    if not type_filters:
        raise ValueError("At least one record type must be included for export.")

    filters.append(or_(*type_filters))
    return query.filter(and_(*filters))


def export_to_dataframe(
    db: Session,
    file_name: str = "export_data.xlsx",
    location_id: Optional[int] = None,
    service_id: Optional[int] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    include_fact: bool = True,
    include_forecast: bool = True,
) -> pd.DataFrame:
    query = _build_export_query(
        db=db,
        location_id=location_id,
        service_id=service_id,
        start_date=start_date,
        end_date=end_date,
        include_fact=include_fact,
        include_forecast=include_forecast,
    )
    data = pd.read_sql(query.statement, db.bind)
    if data.empty:
        raise ValueError("No data found for export.")
    return data.sort_values(by=["Город", "Тип сервиса", "Дата"])


def export_to_excel_bytes(
    db: Session,
    location_id: Optional[int] = None,
    service_id: Optional[int] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    include_fact: bool = True,
    include_forecast: bool = True,
) -> bytes:
    data = export_to_dataframe(
        db=db,
        location_id=location_id,
        service_id=service_id,
        start_date=start_date,
        end_date=end_date,
        include_fact=include_fact,
        include_forecast=include_forecast,
    )
    output = BytesIO()
    data.to_excel(output, index=False, engine="openpyxl")
    output.seek(0)
    return output.getvalue()


def export_to_excel(
    db: Session,
    file_name: str = "export_data.xlsx",
    location_id: Optional[int] = None,
    service_id: Optional[int] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    include_fact: bool = True,
    include_forecast: bool = True,
) -> str:
    data = export_to_dataframe(
        db=db,
        file_name=file_name,
        location_id=location_id,
        service_id=service_id,
        start_date=start_date,
        end_date=end_date,
        include_fact=include_fact,
        include_forecast=include_forecast,
    )
    data.to_excel(file_name, index=False, engine="openpyxl")
    return f"Успешно экспортировано {len(data)} строк в файл {file_name}"


if __name__ == "__main__":
    db = SessionLocal()
    try:
        status = export_to_excel(db)
        print(status)
    finally:
        db.close()
