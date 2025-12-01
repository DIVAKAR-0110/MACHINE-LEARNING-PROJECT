from django.contrib import admin
from .models import *

admin.site.register(Dataset)
admin.site.register(NLPModel)
admin.site.register(ExternalResource)
admin.site.register(ChatTopic)
admin.site.register(ChatMessage)
admin.site.register(DDusers)