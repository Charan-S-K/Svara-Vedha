from django.urls import path
from . import views, mentee_views

urlpatterns =[
    path("",views.dashboard,name='dashboard'),
    path("profile/",views.profile,name='profile'),
    path("profile/timetable/", views.profile_timetable, name="profile_timetable_api"),
    path("mentees/", mentee_views.mentees_management, name="mentees_management"),
    path("mentees/api/add-qr/", mentee_views.mentee_add_qr_api, name="mentee_add_qr_api"),
    path("mentees/api/list/", mentee_views.mentees_list_api, name="mentees_list_api"),
    path("mentees/api/<str:mentee_id>/", mentee_views.mentee_detail_api, name="mentee_detail_api"),
    path("mentees/api/<str:mentee_id>/delete/", mentee_views.mentee_delete_api, name="mentee_delete_api"),
    path("mentees/api/<str:mentee_id>/leetcode-refresh/", mentee_views.mentee_leetcode_refresh_api, name="mentee_leetcode_refresh_api"),
    path(
    "change-password/",
    views.change_password,
    name="change_password"
),
path(
    "verify-password-otp/",
    views.verify_password_otp,
    name="verify_password_otp"
),
]