#!/bin/bash
# Start script for Render

cd ml_project
gunicorn ml_project.wsgi --log-file -
