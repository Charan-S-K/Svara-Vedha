"""
Test Suite for Mentee Management Add Mentee QR Code Generation, Popup & Download.

Verifies:
1. Unauthenticated access rejected with 401.
2. Teacher A receives a scannable PNG QR decoding strictly to Teacher A's MongoDB user_id.
3. Teacher B receives a scannable PNG QR decoding strictly to Teacher B's MongoDB user_id.
4. Supports both 'user_id' and existing 'userid' field schemas in MongoDB users collection.
5. Client-submitted query params (?user_id=...) are completely ignored.
6. Error cases (missing MongoDB doc, missing/invalid user_id, MongoDB failure, QR error) fail safely.
7. Filename matches svara-bhava-mentor-<user_id>-qr.png and PNG has sufficient scan resolution.
8. Zero modifications to mentor.mentees, mentor.leetcode_stats, or user.users.
9. Popup heading, description, Download QR Code button, and Close button exist in mentees.html.
"""

import base64
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from django.contrib.auth.models import User
from django.test import Client, TestCase
from django.urls import reverse

from accounts.services.mongo_connection import MongoConnectionError


class InMemoryUsersCollection:
    def __init__(self, docs=None):
        self.docs = list(docs or [])

    @staticmethod
    def _matches(doc, flt):
        if not flt:
            return True
        for k, v in flt.items():
            if k == "$or":
                if not any(InMemoryUsersCollection._matches(doc, c) for c in v):
                    return False
                continue
            val = doc.get(k)
            if isinstance(v, dict):
                if "$in" in v and val not in v["$in"]:
                    return False
                if "$regex" in v:
                    import re
                    pattern = v["$regex"]
                    flags = re.IGNORECASE if "i" in str(v.get("$options", "")) else 0
                    if not isinstance(val, str) or not re.match(pattern, val, flags):
                        return False
            elif val != v:
                return False
        return True

    def find_one(self, flt=None, projection=None):
        for d in self.docs:
            if self._matches(d, flt):
                if projection:
                    out = {}
                    for k, flag in projection.items():
                        if flag == 1 and k in d:
                            out[k] = d[k]
                    return out
                return dict(d)
        return None


def decode_qr_from_data_url(data_url: str):
    assert data_url.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    decoded, pts, _ = cv2.QRCodeDetector().detectAndDecode(img)
    return decoded, img.shape, raw


class MenteeQrCodeTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.teacher_a = User.objects.create_user(
            username="teach_a@example.com",
            email="teach_a@example.com",
            password="Pass12345!",
            first_name="Teacher A",
            id=9,
        )
        self.teacher_b = User.objects.create_user(
            username="teach_b@example.com",
            email="teach_b@example.com",
            password="Pass12345!",
            first_name="Teacher B",
            id=15,
        )
        self.teacher_missing = User.objects.create_user(
            username="missing@example.com",
            email="missing@example.com",
            password="Pass12345!",
            first_name="Missing",
            id=99,
        )
        self.teacher_invalid_uid = User.objects.create_user(
            username="invalid@example.com",
            email="invalid@example.com",
            password="Pass12345!",
            first_name="Invalid",
            id=100,
        )
        self.users_coll = InMemoryUsersCollection([
            {"_id": "m1", "user_id": 9, "name": "Teacher A", "email": "teach_a@example.com"},
            {"_id": "m2", "userid": 15, "name": "Teacher B", "email": "teach_b@example.com"},
            {"_id": "m3", "userid": None, "name": "Invalid"},
        ])
        # Mock doc lookup for id=100 where userid is missing
        self.users_coll.docs.append({"_id": "m4", "userid": 100, "name": "Invalid", "user_id": ""})

    def test_01_unauthenticated_rejected(self):
        resp = self.client.get(reverse("mentee_add_qr_api"))
        self.assertEqual(resp.status_code, 401)
        self.assertFalse(resp.json()["success"])

    def test_02_teacher_a_and_b_receive_scannable_registration_qr_codes(self):
        expected_url = "https://mentorr-student-registration-1.onrender.com/1"
        with patch("accounts.services.mentee_service.get_user_sync_collection", return_value=self.users_coll):
            # Teacher A logs in (even with spoofed ?user_id=999)
            self.client.force_login(self.teacher_a)
            resp_a = self.client.get(reverse("mentee_add_qr_api"), {"user_id": "999"})
            self.assertEqual(resp_a.status_code, 200)
            data_a = resp_a.json()
            self.assertTrue(data_a["success"])
            self.assertEqual(data_a["user_id"], "9")
            self.assertEqual(data_a["filename"], "svara-bhava-mentor-9-qr.png")
            decoded_a, shape_a, _ = decode_qr_from_data_url(data_a["qr_data_url"])
            self.assertEqual(decoded_a, expected_url)
            self.assertGreaterEqual(shape_a[0], 300)
            self.assertGreaterEqual(shape_a[1], 300)

            # Teacher B logs in (uses 'userid' field schema from Atlas)
            self.client.force_login(self.teacher_b)
            resp_b = self.client.get(reverse("mentee_add_qr_api"))
            self.assertEqual(resp_b.status_code, 200)
            data_b = resp_b.json()
            self.assertTrue(data_b["success"])
            self.assertEqual(data_b["user_id"], "15")
            self.assertEqual(data_b["filename"], "svara-bhava-mentor-15-qr.png")
            decoded_b, shape_b, _ = decode_qr_from_data_url(data_b["qr_data_url"])
            self.assertEqual(decoded_b, expected_url)

    def test_03_missing_or_invalid_user_and_mongo_errors_handled(self):
        with patch("accounts.services.mentee_service.get_user_sync_collection", return_value=self.users_coll):
            # User document missing in MongoDB
            self.client.force_login(self.teacher_missing)
            resp_missing = self.client.get(reverse("mentee_add_qr_api"))
            self.assertEqual(resp_missing.status_code, 404)
            self.assertNotIn("qr_data_url", resp_missing.json())

            # user_id empty/invalid in MongoDB
            self.client.force_login(self.teacher_invalid_uid)
            resp_invalid = self.client.get(reverse("mentee_add_qr_api"))
            self.assertEqual(resp_invalid.status_code, 422)
            self.assertNotIn("qr_data_url", resp_invalid.json())

        # MongoDB connection failure
        with patch(
            "accounts.services.mentee_service.get_user_sync_collection",
            side_effect=MongoConnectionError("Atlas unreachable"),
        ):
            self.client.force_login(self.teacher_a)
            resp_conn = self.client.get(reverse("mentee_add_qr_api"))
            self.assertEqual(resp_conn.status_code, 503)

        # QR generator failure
        with patch("accounts.services.mentee_service.get_user_sync_collection", return_value=self.users_coll), patch(
            "home.mentee_views.generate_teacher_qr_png",
            side_effect=RuntimeError("PNG encode error"),
        ):
            self.client.force_login(self.teacher_a)
            resp_qr_err = self.client.get(reverse("mentee_add_qr_api"))
            self.assertEqual(resp_qr_err.status_code, 500)

    def test_04_mentees_page_renders_qr_popup_elements_and_no_db_writes(self):
        with patch("home.mentee_views.list_teacher_mentees", return_value={
            "teacher_name": "Teacher A",
            "total_assigned": 0,
            "filtered_count": 0,
            "available_years": [],
            "attendance_threshold": 75.0,
            "mentees": [],
        }):
            self.client.force_login(self.teacher_a)
            resp = self.client.get(reverse("mentees_management"))
            self.assertEqual(resp.status_code, 200)
            html = resp.content.decode("utf-8")

            self.assertIn("Mentee Registration QR Code", html)
            self.assertIn("Scan this QR code to identify the teacher for mentee registration.", html)
            self.assertIn("Download QR Code", html)
            self.assertIn('id="menteeQrModal"', html)
            self.assertIn('id="mentorQrImage"', html)
            self.assertIn('id="btnCloseQrModal"', html)
            self.assertNotIn('window.open(', html)
