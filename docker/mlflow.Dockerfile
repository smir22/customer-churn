FROM python:3.11-slim

RUN pip install --no-cache-dir \
    mlflow==3.15.1 \
    psycopg2-binary==2.9.12 \
    cryptography==46.0.3

EXPOSE 5000