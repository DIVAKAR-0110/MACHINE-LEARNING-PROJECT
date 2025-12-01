"""
URL configuration for ml_project project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from nlpapp import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path('upload-dataset/', views.upload_dataset, name='upload_dataset'),
    path('ask_question/', views.ask_question, name='ask_question'),
    path('api/chat/', views.chat_api, name='chat_api'),
    path('chat/', views.chat_view, name='chat_view'),


    path('image_analyze',views.image_analyze,name='image_analyze'),


    path('',views.main_view,name='main_view'),
    path('profile_view/<int:userid>/', views.profile_view, name='profile_view'),
    path('login_view/',views.login_view,name='login_view'),
    path('signup_view/',views.signup_view,name='signup_view'),
    path("image_generator/<int:userid>/", views.image_generator_view, name="image_generator"),
    path("start_generation/<int:userid>/", views.start_generation, name="start_generation"),
    path("get_progress/", views.get_progress, name="get_progress"),
    path("toggle_favorite/", views.toggle_favorite, name="toggle_favorite"),
    path("ruf_view/",views.ruf_view,name='ruf_view'),
    path('cancel_generation/', views.cancel_generation, name='cancel_generation'),
    path('upload_video/',views.upload_video,name='upload_video'),
    path('home/',views.home,name='home'),


]
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])

