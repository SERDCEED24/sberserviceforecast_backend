from sqlalchemy_schemadisplay import create_schema_graph
from models import Base # Импортируем базовый класс моделей
from database import engine

def generate_db_diagram():
    # Создаем граф на основе метаданных SQLAlchemy
    graph = create_schema_graph(
        engine=engine,
        metadata=Base.metadata,
        show_datatypes=True,   # Показывать типы данных (Integer, Float и т.д.)
        show_indexes=True,     # Показывать индексы (PK, FK)
        rankdir='LR',          # Направление графа: Left-to-Right
        concentrate=False      # Не сливать линии связей в одну
    )

    # Сохраняем результат в файл
    graph.write_png('db_schema_diagram.png')
    print("Диаграмма успешно сохранена в файл db_schema_diagram.png")

if __name__ == "__main__":
    generate_db_diagram()