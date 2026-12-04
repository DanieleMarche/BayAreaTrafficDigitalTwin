# One image for the three programs of the twin (consumer, producer, dashboard): see docker-compose.yml
FROM python:3.12-slim

# Print the logs immediately
ENV PYTHONUNBUFFERED=1
WORKDIR /app

# The packages first: they are installed again only when requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Stop the programs like Ctrl+C does
STOPSIGNAL SIGINT
