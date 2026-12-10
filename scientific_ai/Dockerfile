FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY optiqai ./optiqai
RUN pip install --no-cache-dir . && useradd --create-home scientist && mkdir /data && chown scientist /data
USER scientist
WORKDIR /data
CMD ["python","-m","optiqai","demo"]
