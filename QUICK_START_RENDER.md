# Quick Start: Deploy to Render

## What I've Created For You

✅ **requirements.txt** - All Python dependencies (Django, gunicorn, PostgreSQL driver, ML libraries)
✅ **Procfile** - Render process definition for web service startup
✅ **render.yaml** - Full infrastructure configuration (web service + database)
✅ **.env.example** - Template for environment variables
✅ **settings.py updated** - Added environment variable support
✅ **RENDER_DEPLOYMENT.md** - Comprehensive deployment guide
✅ **All files committed and pushed to GitHub**

## Quick 3-Step Deployment

### Step 1: Go to Render Dashboard
Visit https://dashboard.render.com and sign up/login

### Step 2: Create Web Service
1. Click "New +" → "Web Service"
2. Select your GitHub repo: **DIVAKAR-0110/MACHINE-LEARNING-PROJECT**
3. Fill in deployment details:
   - **Name**: ml-django-app
   - **Region**: Oregon (or your preferred)
   - **Branch**: master
   - **Build Command**: 
     ```
     pip install -r requirements.txt && python ml_project/manage.py migrate && python ml_project/manage.py collectstatic --noinput
     ```
   - **Start Command**: 
     ```
     gunicorn ml_project.ml_project.wsgi --log-file -
     ```

### Step 3: Add Environment Variables
In the Render dashboard, add these environment variables:

```
DEBUG=false
SECRET_KEY=(generate one from Django shell: from django.core.management.utils import get_random_secret_key; print(get_random_secret_key()))
ALLOWED_HOSTS=your-app-name.onrender.com,localhost
YOUTUBE_API_KEY=your-actual-key
GOOGLE_API_KEY=your-actual-key
SEARCH_ENGINE_ID=your-actual-id
```

### Step 4: Create Database (Optional)
If you want Render to host PostgreSQL:
1. Click "New +" → "PostgreSQL"
2. Keep defaults, create database
3. Copy the connection string
4. Add to web service as `DATABASE_URL` environment variable

## After Deployment

Once deployed, you'll get a URL like: `https://ml-django-app.onrender.com`

To create a superuser:
1. Go to your service → Click "Shell" tab
2. Run: `python ml_project/manage.py createsuperuser`
3. Access admin at: `https://ml-django-app.onrender.com/admin`

## Important Notes

- The **Free tier** is great for testing but has limitations
- Your app will sleep after 15 minutes of inactivity (free tier)
- **Keep API keys private** - Never commit `.env` with real credentials
- For production, consider upgrading to paid tier

## Troubleshooting

If your app doesn't start:
1. Check Logs tab for error messages
2. Verify all environment variables are set
3. Ensure DATABASE_URL is correct if using database
4. Check that migrations complete in Build Logs

For detailed help, see **RENDER_DEPLOYMENT.md** in the repository.

---
Happy deploying! 🚀
