# The official Airflow image plus the f1platform package.
FROM apache/airflow:3.4.1-python3.11

USER root
RUN mkdir -p /opt/f1 && chown airflow:root /opt/f1
USER airflow
WORKDIR /opt/f1

# f1platform gets its own virtual environment, so its packages never clash with Airflow's.
COPY --chown=airflow:root pyproject.toml README.md* ./
COPY --chown=airflow:root src ./src
RUN python -m venv .venv && PIP_USER=false .venv/bin/pip install --no-cache-dir -e .

WORKDIR /opt/airflow