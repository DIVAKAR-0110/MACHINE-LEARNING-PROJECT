# Django Project Deployment Guide - Render

This guide will help you deploy your Django NLP project to Render.com.

## Prerequisites

1. GitHub account with your repository pushed
2. Render.com account (sign up at https://render.com)
3. Environment variables configured

## Deployment Steps

### Step 1: Prepare Your Repository

All preparation files have been created:
- ✅ `requirements.txt` - Python dependencies
- ✅ `Procfile` - Render process definition
- ✅ `render.yaml` - Render infrastructure configuration
- ✅ `.env.example` - Environment variables template

### Step 2: Create Environment Variables

Before deploying, you need to set up environment variables on Render:

1. Generate a secure SECRET_KEY:
   ```python
   from django.core.management.utils import get_random_secret_key
   print(get_random_secret_key())
   ```

2. On Render dashboard, set these environment variables:
   - `DEBUG` = false
   - `SECRET_KEY` = your-generated-secret-key
   - `ALLOWED_HOSTS` = your-app-name.onrender.com
   - `DATABASE_URL` = (provided by Render after database creation)
   - `YOUTUBE_API_KEY` = your-api-key
   - `GOOGLE_API_KEY` = your-api-key
   - `SEARCH_ENGINE_ID` = your-search-engine-id

### Step 3: Deploy on Render

#### Option A: Using Render Dashboard (Recommended for First Deployment)

1. Go to https://dashboard.render.com
2. Click "New +" → "Web Service"
3. Connect your GitHub repository (DIVAKAR-0110/MACHINE-LEARNING-PROJECT)
4. Configure the service:
   - **Name**: ml-django-app
   - **Environment**: Python
   - **Region**: Oregon or your preferred region
   - **Branch**: main
   - **Build Command**: 
     ```
     pip install -r requirements.txt && python ml_project/manage.py migrate && python ml_project/manage.py collectstatic --noinput
     ```
   - **Start Command**: 
     ```
     gunicorn ml_project.ml_project.wsgi --log-file -
     ```
5. Add Environment Variables (see Step 2)
6. Select **Free Plan** (or paid if you want better performance)
7. Click "Create Web Service"

#### Option B: Using render.yaml (Infrastructure as Code)

1. Update `render.yaml` with your preferences
2. Push changes to GitHub
3. Go to Render dashboard → New → Web Service
4. Select your GitHub repo
5. Choose "Deploy using render.yaml"

### Step 4: Add PostgreSQL Database

If using Render-hosted database:

1. On Render dashboard, click "New +" → "PostgreSQL"
2. Configure:
   - **Name**: ml-postgres-db
   - **Database**: mldb
   - **User**: mldbuser
   - **Region**: Same as your web service
   - **Plan**: Free or standard
3. Copy the connection string
4. Add to web service environment variables as `DATABASE_URL`

### Step 5: Run Migrations

After first deployment:

1. Go to your service on Render dashboard
2. Click "Shell" tab
3. Run:
   ```bash
   python ml_project/manage.py migrate
   python ml_project/manage.py createsuperuser
   ```

### Step 6: Configure Static Files

Render automatically serves static files from `STATIC_ROOT` if configured properly.
This is already set up in settings.py:
- `STATIC_URL = '/static/'`
- `STATIC_ROOT = os.path.join(BASE_DIR, 'staticfiles')`

### Step 7: Monitor Logs

1. Go to your service on Render dashboard
2. Click "Logs" tab to monitor deployment and runtime logs
3. Check for any errors during migrations or startup

## Troubleshooting

### Issue: Service keeps restarting
- Check logs for database connection errors
- Verify DATABASE_URL environment variable is set
- Check if migrations are failing

### Issue: Static files not loading
- Run `python manage.py collectstatic` in Shell
- Verify STATIC_ROOT and STATIC_URL settings

### Issue: 502 Bad Gateway
- Check logs for application errors
- Verify all environment variables are set
- Check if migrations completed successfully

### Issue: Database connection refused
- Verify DATABASE_URL is correct
- Ensure database service is running
- Check firewall/network settings

## Important Notes

⚠️ **Security**:
- Never commit `.env` file with real credentials
- Always use `.env.example` as template
- Rotate API keys if exposed

⚠️ **Performance**:
- Free tier has limited resources
- Large ML models may need paid tier
- Consider using cloud storage for media files

⚠️ **Database**:
- Free PostgreSQL tier on Render has limitations
- Consider backing up data regularly
- For production, use managed database services

## Helpful Commands

```bash
# Create superuser in Render shell
python ml_project/manage.py createsuperuser

# Run migrations
python ml_project/manage.py migrate

# Collect static files
python ml_project/manage.py collectstatic --noinput

# Check Django setup
python ml_project/manage.py check

# View database info
python ml_project/manage.py dbshell
```

## Additional Resources

- [Render Documentation](https://render.com/docs)
- [Django Deployment Checklist](https://docs.djangoproject.com/en/5.1/howto/deployment/checklist/)
- [Gunicorn Documentation](https://gunicorn.org/)

## Support

For Render-specific issues, contact: support@render.com
For Django issues, visit: https://docs.djangoproject.com/

---
Last Updated: December 1, 2025
