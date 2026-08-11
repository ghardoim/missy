from django.contrib import admin
from .models import Classroom, Enrollment, GuardianStudentRelationship, StudentProfile

admin.site.register([StudentProfile, GuardianStudentRelationship, Classroom, Enrollment])
