import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy.orm import Session
from backend.db.models import LaborCostRecord, RecordType, Location, ServiceType


def generate_forecast_plot(db: Session, location_id: int, service_id: int,
                           show_fact: bool = True, show_forecast: bool = True):
    """
    Генерация графика с фильтрацией по локации, сервису и типу данных.
    """
    plt.figure(figsize=(10, 6))

    # Получаем названия для заголовка
    loc_name = db.query(Location.city_name).filter(Location.id == location_id).scalar()
    srv_name = db.query(ServiceType.service_name).filter(ServiceType.id == service_id).scalar()

    # 1. Отрисовка Факта
    if show_fact:
        fact_type = db.query(RecordType).filter(RecordType.name == "Факт").first()
        fact_data = db.query(LaborCostRecord).filter(
            LaborCostRecord.location_id == location_id,
            LaborCostRecord.service_id == service_id,
            LaborCostRecord.type_id == fact_type.id
        ).order_by(LaborCostRecord.date).all()

        if fact_data:
            dates = [r.date for r in fact_data]
            values = [r.ktr_value for r in fact_data]
            plt.plot(dates, values, marker='o', linestyle='-', color='blue', label='Фактические данные')

    # 2. Отрисовка Прогноза
    if show_forecast:
        forecast_type = db.query(RecordType).filter(RecordType.name == "Прогноз").first()
        forecast_data = db.query(LaborCostRecord).filter(
            LaborCostRecord.location_id == location_id,
            LaborCostRecord.service_id == service_id,
            LaborCostRecord.type_id == forecast_type.id
        ).order_by(LaborCostRecord.date).all()

        if forecast_data:
            dates = [r.date for r in forecast_data]
            values = [r.ktr_value for r in forecast_data]
            # Прогноз рисуем пунктиром, как и договаривались в отчете (п. 3.3.3)
            plt.plot(dates, values, marker='s', linestyle='--', color='red', label='Прогноз')

    plt.title(f"Динамика KTR: {loc_name} ({srv_name})")
    plt.xlabel("Дата")
    plt.ylabel("Коэффициент трудозатрат (KTR)")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Для теста сохраним в файл, в GUI будем передавать объект figure
    plt.savefig("current_forecast_plot.png")
    plt.show()


if __name__ == "__main__":
    from backend.db.database import SessionLocal

    db = SessionLocal()
    # Тестовый запуск: покажи и факт, и прогноз для ID=1
    generate_forecast_plot(db, location_id=1, service_id=1, show_fact=True, show_forecast=True)
    db.close()