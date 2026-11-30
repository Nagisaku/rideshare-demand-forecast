FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install "pymongo>=4.10,<5" "pandas>=2.2,<3" "pyarrow>=17,<20"

COPY load_mongo.py .

ENTRYPOINT ["python", "load_mongo.py"]
