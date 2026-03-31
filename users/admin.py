from django.contrib import admin

# Register your models here.
from .models import Session, UserRegistrationModel
admin.site.register(Session)
admin.site.register(UserRegistrationModel)