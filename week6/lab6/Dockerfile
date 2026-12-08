FROM mcr.microsoft.com/devcontainers/python:3.11

# Set the working directory inside the container
WORKDIR /workspaces/agentic-week6

# Copy the dependency manifest and install
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e . || true

# The rest of the code is mounted via the docker-compose volume
# (.:/workspaces/agentic-week4:cached), so we don't COPY it here.

CMD ["sleep", "infinity"]