FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==2.5.5 \
    pandas==3.1.2 \
    scipy==1.18.1 \
    scikit-learn==1.9.1 \
    joblib==1.6.0 \
    flask \
    gunicorn

COPY app.py predict.py final_model.joblib ./

EXPOSE 8000

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "app:app"]
