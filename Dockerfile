FROM python:3.12-slim

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data ./data
COPY pyproject.toml README.md ./
RUN pip install --no-deps . \
    && mkdir -p /output \
    && chown -R appuser:appuser /app /output

ENV PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

USER appuser
ENTRYPOINT ["dados-agent"]
CMD ["investigate", "data/sample/dengue_municipal.csv", "--hypothesis", "dengue_saneamento", "--output-dir", "/output"]
