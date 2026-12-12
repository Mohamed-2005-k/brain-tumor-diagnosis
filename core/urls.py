"""URLs de l'application core."""
from django.urls import path

from core import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("settings/", views.settings_page, name="settings"),
    path("settings/save/", views.save_settings, name="save_settings"),
    path("api/analyze/", views.start_analysis, name="start_analysis"),
    path("api/progress/<str:patient_id>/", views.get_progress, name="get_progress"),
    path("api/results/<str:patient_id>/", views.get_results_json, name="get_results_json"),
    path("result/<str:patient_id>/", views.result_page, name="result"),
    path("download/pdf/<str:patient_id>/", views.download_pdf, name="download_pdf"),
]
