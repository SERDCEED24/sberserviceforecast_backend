from io import BytesIO

import pandas as pd
from sqlalchemy.orm import Session

from backend.db.database import SessionLocal
from backend.db.models import LaborCostRecord, Location, RecordType, ServiceType
from backend.db.record_types import RECORD_TYPE_DB_NAME, RecordTypeCode


CITY_COLUMN = "Площадка"
SERVICE_COLUMN = "Сервис"
DATE_COLUMN = "Дата"
KTR_COLUMN = "KTR"
FACT_RECORD_TYPE = RECORD_TYPE_DB_NAME[RecordTypeCode.FACT]


def _ensure_fact_record_type(db: Session) -> int:
    fact_type = db.query(RecordType).filter(RecordType.name == FACT_RECORD_TYPE).first()
    if fact_type is None:
        fact_type = RecordType(name=FACT_RECORD_TYPE)
        db.add(fact_type)
        db.flush()
    return fact_type.id


def import_dataframe(db: Session, df: pd.DataFrame) -> dict:
    required_columns = {CITY_COLUMN, SERVICE_COLUMN, DATE_COLUMN, KTR_COLUMN}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    locations_cache = {item.city_name.strip(): item.id for item in db.query(Location).all()}
    services_cache = {item.service_name.strip(): item.id for item in db.query(ServiceType).all()}
    fact_type_id = _ensure_fact_record_type(db)

    inserted = 0
    skipped = 0
    created_locations = 0
    created_services = 0

    for _, row in df.iterrows():
        city = str(row[CITY_COLUMN]).strip()
        service = str(row[SERVICE_COLUMN]).strip()
        record_date = pd.to_datetime(row[DATE_COLUMN]).date()
        ktr_value = float(row[KTR_COLUMN])

        if city not in locations_cache:
            new_location = Location(city_name=city)
            db.add(new_location)
            db.flush()
            locations_cache[city] = new_location.id
            created_locations += 1

        if service not in services_cache:
            new_service = ServiceType(service_name=service)
            db.add(new_service)
            db.flush()
            services_cache[service] = new_service.id
            created_services += 1

        exists = db.query(LaborCostRecord.id).filter(
            LaborCostRecord.date == record_date,
            LaborCostRecord.location_id == locations_cache[city],
            LaborCostRecord.service_id == services_cache[service],
            LaborCostRecord.type_id == fact_type_id,
        ).first()

        if exists:
            skipped += 1
            continue

        db.add(
            LaborCostRecord(
                date=record_date,
                ktr_value=ktr_value,
                location_id=locations_cache[city],
                service_id=services_cache[service],
                type_id=fact_type_id,
            )
        )
        inserted += 1

    db.commit()
    return {
        "inserted": inserted,
        "skipped": skipped,
        "created_locations": created_locations,
        "created_services": created_services,
    }


def process_excel_file(file_path: str) -> dict:
    db = SessionLocal()
    try:
        dataframe = pd.read_excel(file_path)
        return import_dataframe(db, dataframe)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def process_excel_bytes(content: bytes) -> dict:
    db = SessionLocal()
    try:
        dataframe = pd.read_excel(BytesIO(content))
        return import_dataframe(db, dataframe)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
