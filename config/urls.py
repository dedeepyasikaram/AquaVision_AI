"""URL configuration for AquaVision AI Django project."""
from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

admin.site.site_header = "AquaVision AI — Django Administration"
admin.site.site_title = "AquaVision AI Admin"
admin.site.index_title = "Water Clarity Intelligence & IoT Management"

urlpatterns = [
    path("", include("water_quality.urls")),
    path("admin/", admin.site.urls),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
