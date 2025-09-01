FROM python:3.9-slim
WORKDIR /app
COPY . .
RUN pip install pandas scikit-learn mlflow joblib shap click streamlit flask cdflib
CMD ["python", "main_click.py", "--help"]