from django.db import models
from django.contrib.auth.models import User

class Dataset(models.Model):
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    upload = models.FileField(upload_to='datasets/')
    uploaded_at = models.DateTimeField(auto_now_add=True)

class DDusers(models.Model):
    username = models.CharField(max_length=30, unique=True)
    email = models.EmailField(unique=True)
    password = models.CharField(max_length=128)  # Store hashed password!
    profile_pic = models.ImageField(upload_to='profile_pics/', blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.username


class GeneratedImage(models.Model):
    user = models.ForeignKey('DDusers', on_delete=models.CASCADE, related_name="generated_images")
    prompt = models.TextField()
    image = models.ImageField(upload_to='generated_images/')
    is_favorite = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.prompt[:30]}"

class NLPModel(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE,default='')
    name = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)
    model_file = models.FileField(upload_to='models/')
    tokenizer_file = models.FileField(upload_to='tokenizers/')
    description = models.TextField(blank=True)

class ExternalResource(models.Model):
    RESOURCE_CHOICES = [
        ('google', 'Google Search'),
        ('youtube', 'YouTube'),
        ('bing', 'Bing Search'),
    ]
    resource_type = models.CharField(max_length=20, choices=RESOURCE_CHOICES)
    query = models.CharField(max_length=255)
    title = models.CharField(max_length=255)
    url = models.URLField()
    snippet = models.TextField(blank=True)
    fetched_at = models.DateTimeField(auto_now_add=True)


class ChatTopic(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='chat_topics')
    name = models.CharField(max_length=128)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at']

    def __str__(self):
        return f"{self.name} (User: {self.user.username})"


class ChatMessage(models.Model):
    topic = models.ForeignKey(ChatTopic, on_delete=models.CASCADE, related_name='messages')
    sender = models.CharField(max_length=10, choices=[('user', 'User'), ('bot', 'Bot')])
    message = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['timestamp']

    def __str__(self):
        return f"{self.sender}: {self.message[:50]}"