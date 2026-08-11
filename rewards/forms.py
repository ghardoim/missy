from django import forms
from .models import Reward


class RewardForm(forms.ModelForm):
    class Meta:
        model = Reward
        fields = ["name", "description", "reward_type", "asset", "is_active"]
        labels = {
            "name": "Nome",
            "description": "Descrição",
            "reward_type": "Tipo de recompensa",
            "asset": "Arquivo ilustrativo",
            "is_active": "Ativa",
        }
        widgets = {"description": forms.Textarea(attrs={"rows": 3})}
