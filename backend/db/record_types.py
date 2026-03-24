from enum import Enum


class RecordTypeCode(str, Enum):
    FACT = "FACT"
    FORECAST = "FORECAST"


RECORD_TYPE_DB_NAME = {
    RecordTypeCode.FACT: "Факт",
    RecordTypeCode.FORECAST: "Прогноз",
}

