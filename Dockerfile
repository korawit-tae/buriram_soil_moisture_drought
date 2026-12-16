FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BDI_CORS_ORIGINS="*,https://bdi-frontend-b8js0js7b-taeezx44s-projects.vercel.app" \
    PORT=10000

WORKDIR /app

COPY bdi-backend/requirements.txt /app/bdi-backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/bdi-backend/requirements.txt

COPY config.py \
     run_spi3_drought_classification.py \
     train_soil_moisture_regression.py \
     benchmark_soil_moisture_models_spatial.py \
     /app/

COPY 01_boundaries/buriram_district_boundaries.geojson /app/01_boundaries/buriram_district_boundaries.geojson
COPY 06_processed/district_month_rice_weighted.csv /app/06_processed/district_month_rice_weighted.csv
COPY 09_results/climatology_baseline /app/09_results/climatology_baseline
COPY 09_results/soil_moisture_regression /app/09_results/soil_moisture_regression
COPY 09_results/spi3_drought_classification/spi3_district_month_labels.csv /app/09_results/spi3_drought_classification/spi3_district_month_labels.csv
COPY bdi-backend /app/bdi-backend

WORKDIR /app/bdi-backend

# Build SQLite database and ML artifacts during image build (low-memory single-thread fit).
RUN if [ ! -f data/bdi.sqlite3 ]; then python -m scripts.import_data; fi && \
    if [ ! -f app/models/drought_classifier.joblib ]; then python -m scripts.train_risk_model; fi && \
    if [ ! -f /app/09_results/soil_moisture_regression/nested_model_benchmark/soil_moisture_nested_selected_model_2015_2023.joblib ]; then \
        PYTHONPATH=/app python /app/benchmark_soil_moisture_models_spatial.py --final-only --candidate extra_trees_leaf2; \
    fi && \
    chmod -R a+rwX /app/bdi-backend/data

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
