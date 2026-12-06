# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[server]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 quiver \
    && install -d -o quiver -g quiver /home/quiver/data
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
USER quiver
WORKDIR /home/quiver
VOLUME ["/home/quiver/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
ENTRYPOINT ["quiver", "serve", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/home/quiver/data"]
