"""
Views and JSON API endpoints for the SVARA-BHAVA Mentee Management Module.
"""

import base64
import json
import logging
import re
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import render

from accounts.services.mentee_service import (
    ExternalMenteesFetchError,
    InvalidMenteeParameterError,
    InvalidTeacherUserIdError,
    LeetCodeFetchError,
    LeetCodeUserNotFoundError,
    MenteeAuthorizationError,
    MenteeNotFoundError,
    TeacherRecordNotFoundError,
    delete_teacher_mentee,
    generate_teacher_qr_png,
    get_attendance_shortage_threshold,
    get_authenticated_teacher,
    get_teacher_mentee_detail,
    get_teacher_qr_user_id,
    list_teacher_mentees,
    refresh_mentee_leetcode_stats,
)
from accounts.services.mongo_connection import MongoConnectionError

logger = logging.getLogger(__name__)

MENTOR_REGISTRATION_QR_URL = "https://mentorr-student-registration-1.onrender.com/1"


@login_required(login_url="login")
def mentees_management(request):
    """Render the dedicated Mentee Management Page for the authenticated teacher."""
    initial_data = {
        "teacher_name": request.user.first_name or request.user.username,
        "total_assigned": 0,
        "filtered_count": 0,
        "available_years": [],
        "attendance_threshold": get_attendance_shortage_threshold(),
        "mentees": [],
    }
    load_error = ""

    try:
        initial_data = list_teacher_mentees(request.user)
    except ExternalMenteesFetchError as exc:
        logger.warning("External mentees endpoint unavailable while loading mentees page: %s", exc)
        load_error = str(exc) or "Unable to retrieve mentees from the external endpoint right now."
        _, teacher_name = get_authenticated_teacher(request.user)
        initial_data["teacher_name"] = teacher_name
    except MongoConnectionError as exc:
        logger.warning("MongoDB unavailable while loading mentees page: %s", exc)
        load_error = "Unable to connect to MongoDB to load assigned mentees right now."
        _, teacher_name = get_authenticated_teacher(request.user)
        initial_data["teacher_name"] = teacher_name
    except Exception as exc:
        logger.exception("Unexpected error loading mentees management page for user %s", request.user.id)
        load_error = "Unable to load mentees at this time."

    context = {
        "teacher_name": initial_data.get("teacher_name") or request.user.first_name or request.user.username,
        "attendance_threshold": initial_data.get("attendance_threshold", 75.0),
        "mentee_registration_url": getattr(settings, "MENTEE_REGISTRATION_URL", "") or "",
        "initial_mentees_data_json": json.dumps(initial_data),
        "load_error": load_error,
    }
    return render(request, "dashboard/mentees.html", context)


def mentees_list_api(request):
    """GET: Return filtered and sorted mentees assigned to the authenticated teacher."""
    if not request.user.is_authenticated:
        return JsonResponse({"success": False, "error": "Authentication required."}, status=401)
    if request.method != "GET":
        return JsonResponse({"success": False, "error": "Method not allowed."}, status=405)

    query = request.GET.get("q", "")
    sort_order = request.GET.get("sort", "asc")
    year = request.GET.get("year", "")
    backlog_filter = request.GET.get("backlogs", "")
    attendance_filter = request.GET.get("attendance", "")

    try:
        data = list_teacher_mentees(
            request.user,
            query=query,
            sort_order=sort_order,
            year=year,
            backlog_filter=backlog_filter,
            attendance_filter=attendance_filter,
        )
        return JsonResponse({"success": True, **data})
    except InvalidMenteeParameterError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)
    except ExternalMenteesFetchError as exc:
        logger.error("External mentees endpoint error in mentees_list_api: %s", exc)
        return JsonResponse({"success": False, "error": str(exc)}, status=502)
    except MongoConnectionError as exc:
        logger.error("MongoDB unavailable in mentees_list_api: %s", exc)
        return JsonResponse({"success": False, "error": str(exc)}, status=503)
    except Exception:
        logger.exception("Unexpected error listing mentees for user %s", request.user.id)
        return JsonResponse({"success": False, "error": "Unable to retrieve mentees."}, status=500)


def mentee_detail_api(request, mentee_id):
    """GET: Return full profile details for a single mentee owned by the teacher."""
    if not request.user.is_authenticated:
        return JsonResponse({"success": False, "error": "Authentication required."}, status=401)
    if request.method != "GET":
        return JsonResponse({"success": False, "error": "Method not allowed."}, status=405)

    try:
        mentee = get_teacher_mentee_detail(request.user, mentee_id)
        return JsonResponse({"success": True, "mentee": mentee})
    except InvalidMenteeParameterError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)
    except MenteeNotFoundError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=404)
    except MenteeAuthorizationError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=403)
    except MongoConnectionError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=503)
    except Exception:
        logger.exception("Unexpected error fetching mentee %s", mentee_id)
        return JsonResponse({"success": False, "error": "Unable to retrieve mentee details."}, status=500)


def mentee_delete_api(request, mentee_id):
    """POST: Delete only the mentee assignment document owned by the authenticated teacher."""
    if not request.user.is_authenticated:
        return JsonResponse({"success": False, "error": "Authentication required."}, status=401)
    if request.method != "POST":
        return JsonResponse({"success": False, "error": "Method not allowed."}, status=405)

    try:
        deleted = delete_teacher_mentee(request.user, mentee_id)
        return JsonResponse({
            "success": True,
            "message": f"Removed {deleted['name']} ({deleted['usn']}) from your mentees.",
            "deleted": deleted,
        })
    except InvalidMenteeParameterError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)
    except MenteeNotFoundError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=404)
    except MenteeAuthorizationError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=403)
    except MongoConnectionError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=503)
    except Exception:
        logger.exception("Unexpected error deleting mentee %s", mentee_id)
        return JsonResponse({"success": False, "error": "Failed to delete mentee record."}, status=500)


def mentee_leetcode_refresh_api(request, mentee_id):
    """POST: Isolated manual refresh of a mentee's cached LeetCode stats."""
    if not request.user.is_authenticated:
        return JsonResponse({"success": False, "error": "Authentication required."}, status=401)
    if request.method != "POST":
        return JsonResponse({"success": False, "error": "Method not allowed."}, status=405)

    try:
        stats = refresh_mentee_leetcode_stats(request.user, mentee_id)
        return JsonResponse({
            "success": True,
            "message": "LeetCode statistics refreshed.",
            "leetcode_stats": stats,
        })
    except InvalidMenteeParameterError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)
    except MenteeNotFoundError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=404)
    except MenteeAuthorizationError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=403)
    except LeetCodeUserNotFoundError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=404)
    except LeetCodeFetchError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=502)
    except MongoConnectionError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=503)
    except Exception:
        logger.exception("Unexpected error refreshing LeetCode stats for %s", mentee_id)
        return JsonResponse({"success": False, "error": "Failed to refresh LeetCode statistics."}, status=500)


def mentee_add_qr_api(request):
    """
    GET: Retrieve the authenticated teacher's actual user_id from MongoDB users
    and return a PNG QR code encoding only that user_id.
    """
    if not request.user.is_authenticated:
        return JsonResponse(
            {"success": False, "error": "Authentication required. Please log in."},
            status=401,
        )
    if request.method != "GET":
        return JsonResponse(
            {"success": False, "error": "Method not allowed."},
            status=405,
        )

    try:
        teacher_uid = get_teacher_qr_user_id(request.user)
        png_bytes = generate_teacher_qr_png(MENTOR_REGISTRATION_QR_URL)
        safe_id_part = re.sub(r"[^A-Za-z0-9_-]", "", teacher_uid) or "unknown"
        encoded_png = base64.b64encode(png_bytes).decode("ascii")
        return JsonResponse({
            "success": True,
            "user_id": teacher_uid,
            "filename": f"svara-bhava-mentor-{safe_id_part}-qr.png",
            "qr_data_url": f"data:image/png;base64,{encoded_png}",
        })
    except TeacherRecordNotFoundError as exc:
        logger.warning("QR generation aborted: user document not found for auth user %s", request.user.id)
        return JsonResponse({"success": False, "error": str(exc)}, status=404)
    except InvalidTeacherUserIdError as exc:
        logger.warning("QR generation aborted: invalid user_id for auth user %s", request.user.id)
        return JsonResponse({"success": False, "error": str(exc)}, status=422)
    except MongoConnectionError as exc:
        logger.error("MongoDB unavailable during mentor QR generation: %s", exc)
        return JsonResponse(
            {"success": False, "error": "Unable to connect to MongoDB to retrieve your mentor ID."},
            status=503,
        )
    except Exception:
        logger.exception("Unexpected error generating mentor QR code for auth user %s", request.user.id)
        return JsonResponse(
            {"success": False, "error": "Failed to generate QR code. Please try again."},
            status=500,
        )
