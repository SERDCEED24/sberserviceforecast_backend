from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
import os

# Загружаем переменные из файла .env в систему
load_dotenv()

# Достаем ссылку из переменных окружения
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("Критическая ошибка: DATABASE_URL не найден в файле .env")

# Создаем движок (Engine)
engine = create_engine(DATABASE_URL)

# Настраиваем фабрику сессий для работы с транзакциями
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Базовый класс, от которого будем наследовать сущности
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()