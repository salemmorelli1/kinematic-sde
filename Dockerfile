FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
COPY README.md pyproject.toml ./
COPY src ./src
RUN python -m pip install . && useradd --uid 10001 --create-home lab
USER 10001
EXPOSE 8001
HEALTHCHECK --interval=5s --timeout=4s --start-period=25s --retries=8 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/healthz',timeout=3).read()"
CMD ["python","-m","uvicorn","kinematic_sde.api:app","--host","0.0.0.0","--port","8001"]
