from django.db import models


class Reward(models.Model):
    class Type(models.TextChoices):
        BADGE = "BADGE", "Badge"
        MEDAL = "MEDAL", "Medalha"
        STAMP = "STAMP", "Carimbo"

    name = models.CharField(max_length=150)
    description = models.TextField(blank=True)
    reward_type = models.CharField(max_length=10, choices=Type.choices)
    asset = models.ForeignKey("learning.Asset", on_delete=models.PROTECT, blank=True, null=True, related_name="rewards")
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class CaseVersionReward(models.Model):
    case_version = models.ForeignKey("learning.CaseVersion", on_delete=models.CASCADE, related_name="reward_links")
    reward = models.ForeignKey(Reward, on_delete=models.PROTECT, related_name="case_version_links")

    class Meta:
        constraints = [models.UniqueConstraint(fields=["case_version", "reward"], name="unique_case_reward")]


class StudentReward(models.Model):
    student = models.ForeignKey("classrooms.StudentProfile", on_delete=models.PROTECT, related_name="rewards")
    reward = models.ForeignKey(Reward, on_delete=models.PROTECT, related_name="student_grants")
    progress = models.ForeignKey("learning.StudentCaseProgress", on_delete=models.PROTECT, related_name="reward_grants")
    granted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["student", "reward", "progress"], name="unique_student_reward_progress")]

