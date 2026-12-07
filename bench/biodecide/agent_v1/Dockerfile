# The container the demo's agent works in: Python with the usual analysis packages and nothing else.
# Built once by `bd_agent.py image`; at run time it has no network, read-only inputs and a small scratch folder.
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy pandas scipy statsmodels \
    && pip freeze > /etc/pip-freeze.txt \
    && mkdir -p /work /inputs
WORKDIR /work
