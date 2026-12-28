FROM python:3.12-slim
# só a leitura das previsões: sem LightGBM nem PyTorch
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY carga/__init__.py carga/api.py carga/
COPY registro/*.json registro/
COPY registro/previsoes registro/previsoes
RUN useradd --no-create-home api
USER api
EXPOSE 8000
CMD ["uvicorn", "carga.api:app", "--host", "0.0.0.0", "--port", "8000"]
