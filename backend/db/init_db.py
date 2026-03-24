from backend.db import models
from backend.db.database import Base, engine


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    print("База данных успешно инициализирована!")


if __name__ == "__main__":
    init_db()
