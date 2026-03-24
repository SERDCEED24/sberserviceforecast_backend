from sqlalchemy import Column, Integer, String, Float, Date, ForeignKey, BigInteger, UniqueConstraint
from backend.db.database import Base


class Location(Base):
    """Справочник населенных пунктов"""
    __tablename__ = "locations"

    id = Column(Integer, primary_key=True, index=True)
    # Название города делаем уникальным (бывший естественный ключ)
    city_name = Column(String, unique=True, nullable=False)


class ServiceType(Base):
    """Справочник типов сервиса"""
    __tablename__ = "service_types"

    id = Column(Integer, primary_key=True, index=True)
    # Название сервиса тоже должно быть уникальным
    service_name = Column(String, unique=True, nullable=False)


class RecordType(Base):
    """Справочник типов записей (Факт / Прогноз и т. п.)"""
    __tablename__ = "record_types"

    id = Column(Integer, primary_key=True, index=True)
    # Название типа: "Факт" или "Прогноз"
    name = Column(String, unique=True, nullable=False)


class LaborCostRecord(Base):
    """Центральная таблица с записями трудозатрат (ktr)"""
    __tablename__ = "labor_cost_records"

    id = Column(BigInteger, primary_key=True, index=True)
    date = Column(Date, nullable=False)
    ktr_value = Column(Float, nullable=False)

    # Внешние ключи
    location_id = Column(Integer, ForeignKey("locations.id", ondelete="CASCADE"), nullable=False)
    service_id = Column(Integer, ForeignKey("service_types.id", ondelete="CASCADE"), nullable=False)
    type_id = Column(Integer, ForeignKey("record_types.id", ondelete="CASCADE"), nullable=False)

    # Составное ограничение уникальности:
    # нельзя добавить ktr для того же города, типа сервиса, типа записи и даты дважды.
    __table_args__ = (
        UniqueConstraint('date', 'location_id', 'service_id', 'type_id',
                         name='_date_loc_serv_type_uc'),
    )
