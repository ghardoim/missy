from django.contrib import admin
from .models import CaseVersionReward, Reward, StudentReward

admin.site.register([Reward, CaseVersionReward, StudentReward])
