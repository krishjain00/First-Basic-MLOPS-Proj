#!/bin/bash

set -e

echo "=== Running ML pipeline ==="
dvc repro

echo "=== Building Docker image ==="
docker build -t iris-ml-api .

echo "=== Pipeline completed successfully ==="