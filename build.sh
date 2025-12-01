#!/bin/bash
# This script runs the build steps for Render deployment

echo "Installing dependencies..."
pip install -r requirements.txt

echo "Running migrations..."
cd ml_project
python manage.py migrate

echo "Collecting static files..."
python manage.py collectstatic --noinput

echo "Build completed successfully!"
