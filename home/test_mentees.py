"""
Comprehensive Test Suite for the SVARA-BHAVA Mentee Management Module.
"""

from datetime import datetime, timedelta, timezone
import io
import json
import os
from unittest.mock import MagicMock, patch

from bson import ObjectId
from django.contrib.auth.models import User
from django.test import Client, TestCase
from django.urls import reverse

from accounts.models import AttendanceRecord
from accounts.services.mentee_service import (
    refresh_due_leetcode_stats,
)


class InMemoryMongoColl:
    """In-memory PyMongo collection double supporting find, find_one, update_one, delete_one."""

    def __init__(self, docs=None):
        self.docs = list(docs or [])

    def index_information(self):
        return {}

    def create_index(self, *args, **kwargs):
        return "idx_mock"

    @staticmethod
    def _matches(doc, flt):
        if not flt:
            return True
        for k, v in flt.items():
            if k == "$or":
                if not any(InMemoryMongoColl._matches(doc, clause) for clause in v):
                    return False
                continue
            doc_val = doc.get(k)
            if isinstance(v, dict):
                if "$in" in v and doc_val not in v["$in"]:
                    return False
                if "$exists" in v and ((k in doc) != bool(v["$exists"])):
                    return False
                if "$ne" in v and doc_val == v["$ne"]:
                    return False
            elif doc_val != v:
                return False
        return True

    def find(self, flt=None, projection=None):
        matched = [dict(d) for d in self.docs if self._matches(d, flt)]
        if projection:
            out = []
            include_keys = [k for k, val in projection.items() if val == 1]
            for d in matched:
                item = {k: d[k] for k in include_keys if k in d}
                if projection.get("_id", 1) != 0 and "_id" in d:
                    item["_id"] = d["_id"]
                out.append(item)
            return out
        return matched

    def find_one(self, flt=None, projection=None):
        results = self.find(flt, projection)
        return results[0] if results else None

    def update_one(self, flt, update_doc, upsert=False):
        res = MagicMock()
        target = next((d for d in self.docs if self._matches(d, flt)), None)
        set_fields = update_doc.get("$set", {})
        if target is not None:
            target.update(set_fields)
            res.matched_count = 1
            res.modified_count = 1
            res.upserted_id = None
            return res
        if upsert:
            new_doc = {"_id": ObjectId()}
            new_doc.update(set_fields)
            self.docs.append(new_doc)
            res.matched_count = 0
            res.upserted_id = new_doc["_id"]
            return res
        res.matched_count = 0
        res.upserted_id = None
        return res

    def delete_one(self, flt):
        res = MagicMock()
        for idx, d in enumerate(self.docs):
            if self._matches(d, flt):
                self.docs.pop(idx)
                res.deleted_count = 1
                return res
        res.deleted_count = 0
        return res


class InMemoryMongoClient:
    def __init__(self, dbs):
        self._dbs = dbs

    def __getitem__(self, name):
        return self._dbs.setdefault(name, {})


class MenteeManagementTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.teacher_a = User.objects.create_user(
            username="teacher_a@example.com",
            email="teacher_a@example.com",
            password="Password123!",
            first_name="Prof. Aarav",
        )
        self.teacher_b = User.objects.create_user(
            username="teacher_b@example.com",
            email="teacher_b@example.com",
            password="Password123!",
            first_name="Prof. Meera",
        )
        self.student_user = User.objects.create_user(
            username="student_a1@example.com",
            email="student_a1@example.com",
            password="StudentPass123!",
            first_name="Ananya Rao",
        )
        AttendanceRecord.objects.create(
            user=self.student_user,
            status="PRESENT",
            latitude=12.90,
            longitude=77.50,
            distance_meters=50.0,
            accuracy_meters=10.0,
            similarity=0.88,
        )

        self.oid_a1 = ObjectId()
        self.oid_a2 = ObjectId()
        self.oid_a3 = ObjectId()
        self.oid_b1 = ObjectId()

        self.mentees_coll = InMemoryMongoColl([
            {
                "_id": self.oid_a1,
                "name": "Zoya Khan",
                "usn": "1JS23IS099",
                "email": "zoya@example.com",
                "phone": "9876500001",
                "photo": "https://example.com/zoya.jpg",
                "address": "Jayanagar, Bengaluru",
                "current_year": 2,
                "backlogs": 2,
                "attendance_percentage": 68.5,
                "mentor_id": self.teacher_a.id,
                "leetcode_username": "zoya_lc",
                "created_at": datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
            },
            {
                "_id": self.oid_a2,
                "name": "Ananya Rao",
                "usn": "1JS23IS012",
                "email": "student_a1@example.com",
                "phone": "9876500002",
                "photo": "",
                "address": "Banashankari, Bengaluru",
                "current_year": 2,
                "backlogs": 0,
                "mentor_id": self.teacher_a.id,
                "leetcode_username": "ananya_lc",
                "created_at": datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc),
            },
            {
                "_id": self.oid_a3,
                "name": "Karthik Nair",
                "usn": "1JS22IS045",
                "email": "karthik@example.com",
                "phone": "9876500003",
                "photo": "",
                "address": "Indiranagar, Bengaluru",
                "current_year": 3,
                "backlogs": 0,
                "attendance_percentage": 91.0,
                "mentor_id": self.teacher_a.id,
                "leetcode_username": "",
                "created_at": datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc),
            },
            {
                "_id": self.oid_b1,
                "name": "Other Teacher Student",
                "usn": "1JS23CS001",
                "email": "other@example.com",
                "phone": "9999999999",
                "photo": "",
                "address": "Mysuru",
                "current_year": 1,
                "backlogs": 1,
                "attendance_percentage": 60.0,
                "mentor_id": self.teacher_b.id,
                "leetcode_username": "other_lc",
            },
        ])

        self.leetcode_coll = InMemoryMongoColl([
            {
                "_id": ObjectId(),
                "mentee_id": self.oid_a1,
                "leetcode_username": "zoya_lc",
                "total_solved": 250,
                "easy": 100,
                "medium": 120,
                "hard": 30,
                "last_synced": datetime.now(timezone.utc) - timedelta(hours=2),
            },
            {
                "_id": ObjectId(),
                "mentee_id": self.oid_a2,
                "leetcode_username": "ananya_lc",
                "total_solved": 140,
                "easy": 80,
                "medium": 50,
                "hard": 10,
                "last_synced": datetime.now(timezone.utc) - timedelta(hours=20),
            },
        ])

        self.users_coll = InMemoryMongoColl([
            {"_id": ObjectId(), "userid": self.teacher_a.id, "name": "Prof. Aarav"},
            {"_id": ObjectId(), "userid": self.teacher_b.id, "name": "Prof. Meera"},
            {"_id": ObjectId(), "userid": self.student_user.id, "name": "Ananya Rao"},
        ])
        self.att_coll = InMemoryMongoColl()

    def _patch_env(self):
        client = InMemoryMongoClient({
            "mentor": {
                "mentees": self.mentees_coll,
                "leetcode_stats": self.leetcode_coll,
            },
            "svaraabhava_biometrics": {
                "attendance_records": self.att_coll,
            },
        })
        return (
            patch("accounts.services.mentee_service.get_mongo_client", return_value=client),
            patch("accounts.services.mentee_service.get_user_sync_collection", return_value=self.users_coll),
            patch("accounts.services.mentee_service.get_attendance_collection", return_value=self.att_coll),
        )

    def _external_mentee_docs(self):
        return [
            {
                "_id": str(d["_id"]),
                **{
                    k: (v.isoformat() if isinstance(v, datetime) else v)
                    for k, v in d.items()
                    if k != "_id"
                },
            }
            for d in [self.mentees_coll.docs[0], self.mentees_coll.docs[1], self.mentees_coll.docs[2]]
        ]

    @staticmethod
    def _mock_json_response(payload):
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = lambda s, *a: False
        return mock_resp

    def test_01_authentication_required_for_page_and_apis(self):
        page_resp = self.client.get(reverse("mentees_management"))
        self.assertEqual(page_resp.status_code, 302)
        self.assertIn("/?next=", page_resp.url)

        api_resp = self.client.get(reverse("mentees_list_api"))
        self.assertEqual(api_resp.status_code, 401)

    def test_02_page_renders_external_mentees_without_live_leetcode_calls(self):
        p1, p2, p3 = self._patch_env()
        payload = {
            "database": "mentor",
            "mentees": self._external_mentee_docs(),
            "users": [{"_id": "u1", "name": "Wrong Users Collection Record", "usn": "WRONGUSER"}],
        }
        mock_resp = self._mock_json_response(payload)
        with p1, p2, p3, patch.dict(os.environ, {"DHYAN": "https://external.example.com/mentees"}), patch(
            "accounts.services.mentee_service.urlopen",
            return_value=mock_resp,
        ) as mock_http:
            self.client.force_login(self.teacher_a)
            resp = self.client.get(reverse("mentees_management"))
            self.assertEqual(resp.status_code, 200)
            html = resp.content.decode("utf-8")

            self.assertIn("Mentee Management", html)
            self.assertIn("Add Mentee", html)
            self.assertIn("Zoya Khan", html)
            self.assertIn("Ananya Rao", html)
            self.assertIn("Karthik Nair", html)
            self.assertNotIn("Wrong Users Collection Record", html)
            self.assertNotIn("https://external.example.com/mentees", html)
            mock_http.assert_called_once()
            self.assertEqual(mock_http.call_args[0][0].full_url, "https://external.example.com/mentees")

    def test_03_cached_leetcode_and_attendance_sources_integrated(self):
        p1, p2, p3 = self._patch_env()
        mock_resp = self._mock_json_response(self._external_mentee_docs())
        with p1, p2, p3, patch.dict(os.environ, {"DHYAN": "https://external.example.com/mentees"}), patch(
            "accounts.services.mentee_service.urlopen",
            return_value=mock_resp,
        ) as mock_http:
            self.client.force_login(self.teacher_a)
            resp = self.client.get(reverse("mentees_list_api"))
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            mock_http.assert_called_once()
            self.assertEqual(mock_http.call_args[0][0].full_url, "https://external.example.com/mentees")

            by_usn = {m["usn"]: m for m in data["mentees"]}
            # Zoya: cached LeetCode 250 + Shortage attendance 68.5%
            self.assertEqual(by_usn["1JS23IS099"]["leetcode_stats"]["total_solved"], 250)
            self.assertTrue(by_usn["1JS23IS099"]["attendance"]["is_shortage"])
            self.assertEqual(by_usn["1JS23IS099"]["attendance"]["display"], "68.5%")

            # Ananya: cached LeetCode 140 + ORM AttendanceRecord fallback (1 Day Recorded)
            self.assertEqual(by_usn["1JS23IS012"]["leetcode_stats"]["total_solved"], 140)
            self.assertEqual(by_usn["1JS23IS012"]["attendance"]["present_days"], 1)
            self.assertEqual(by_usn["1JS23IS012"]["attendance"]["source"], "attendance_records")

            # Karthik: missing LeetCode username placeholder + Sufficient 91%
            self.assertEqual(by_usn["1JS22IS045"]["leetcode_stats"]["display"], "Not Linked")
            self.assertFalse(by_usn["1JS22IS045"]["attendance"]["is_shortage"])

    def test_04_search_sort_and_combined_filters(self):
        p1, p2, p3 = self._patch_env()
        docs = self._external_mentee_docs()
        with p1, p2, p3, patch.dict(os.environ, {"DHYAN": "https://external.example.com/mentees"}), patch(
            "accounts.services.mentee_service.urlopen",
            side_effect=lambda *a, **kw: self._mock_json_response({"mentor": {"mentees": docs}}),
        ):
            self.client.force_login(self.teacher_a)
            url = reverse("mentees_list_api")

            # Ascending sort (default)
            r_asc = self.client.get(url, {"sort": "asc"}).json()
            self.assertEqual([m["name"] for m in r_asc["mentees"]], ["Ananya Rao", "Karthik Nair", "Zoya Khan"])

            # Descending sort
            r_desc = self.client.get(url, {"sort": "desc"}).json()
            self.assertEqual([m["name"] for m in r_desc["mentees"]], ["Zoya Khan", "Karthik Nair", "Ananya Rao"])

            # Case-insensitive search by USN
            r_usn = self.client.get(url, {"q": "1js23is099"}).json()
            self.assertEqual(len(r_usn["mentees"]), 1)
            self.assertEqual(r_usn["mentees"][0]["name"], "Zoya Khan")

            # Combined filter: Year 2 + With Backlogs + Attendance Shortage + Search by name
            r_combo = self.client.get(url, {
                "q": "zoya",
                "year": "2",
                "backlogs": "with_backlogs",
                "attendance": "shortage",
            }).json()
            self.assertEqual([m["usn"] for m in r_combo["mentees"]], ["1JS23IS099"])

            # Sufficient attendance filter
            r_suff = self.client.get(url, {"attendance": "sufficient"}).json()
            self.assertEqual([m["usn"] for m in r_suff["mentees"]], ["1JS22IS045"])

            # Invalid sort parameter rejected
            r_bad = self.client.get(url, {"sort": "hacked"})
            self.assertEqual(r_bad.status_code, 400)

    def test_08_dhyan_missing_or_error_handled_without_dummy_data(self):
        p1, p2, p3 = self._patch_env()
        with p1, p2, p3, patch.dict(os.environ, {"DHYAN": ""}):
            self.client.force_login(self.teacher_a)
            resp_api = self.client.get(reverse("mentees_list_api"))
            self.assertEqual(resp_api.status_code, 502)
            self.assertFalse(resp_api.json()["success"])

            resp_page = self.client.get(reverse("mentees_management"))
            self.assertEqual(resp_page.status_code, 200)
            self.assertIn("DHYAN environment variable is not configured", resp_page.content.decode("utf-8"))

        with p1, p2, p3, patch.dict(os.environ, {"DHYAN": "https://external.example.com/mentees"}), patch(
            "accounts.services.mentee_service.urlopen",
            return_value=self._mock_json_response({"users": [{"name": "Only Users"}]}),
        ):
            self.client.force_login(self.teacher_a)
            resp_bad = self.client.get(reverse("mentees_list_api"))
            self.assertEqual(resp_bad.status_code, 502)
            self.assertFalse(resp_bad.json()["success"])

    def test_09_dhyan_mongodb_uri_reads_mentor_mentees_schema(self):
        p1, p2, p3 = self._patch_env()
        dhyan_mentees_coll = InMemoryMongoColl([
            {
                "_id": ObjectId(),
                "full_name": "Aarav Sharma",
                "usn": "1JS23CS010",
                "email": "aarav@example.com",
                "phone": "9900112233",
                "profile_photo": "photos/test-aarav.jpg",
                "address": "Bengaluru",
                "current_year": 2,
                "backlogs": 0,
                "leetcode_username": "aarav_lc",
                "leetcode_stats": {
                    "total": 719,
                    "easy": 129,
                    "medium": 432,
                    "hard": 158,
                    "last_synced": datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc),
                },
                "mentor_id": "1",
            }
        ])
        dhyan_users_coll = InMemoryMongoColl([
            {"_id": ObjectId(), "user_id": "1", "name": "Mentor One", "role": "mentor"}
        ])
        dhyan_client = InMemoryMongoClient({
            "mentor": {
                "mentees": dhyan_mentees_coll,
                "users": dhyan_users_coll,
            }
        })
        with p1, p2, p3, patch.dict(
            os.environ,
            {"DHYAN": "mongodb+srv://user:pass@mentorcluster.example.net/?retryWrites=true&w=majority"},
        ), patch(
            "accounts.services.mentee_service._get_dhyan_mongo_client",
            return_value=dhyan_client,
        ):
            self.client.force_login(self.teacher_a)
            resp = self.client.get(reverse("mentees_list_api"))
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["total_assigned"], 1)
            mentee = data["mentees"][0]
            self.assertEqual(mentee["name"], "Aarav Sharma")
            self.assertEqual(mentee["photo"], "photos/test-aarav.jpg")
            self.assertEqual(mentee["leetcode_stats"]["total_solved"], 719)
            self.assertEqual(mentee["leetcode_stats"]["easy"], 129)
            self.assertEqual(mentee["leetcode_stats"]["medium"], 432)
            self.assertEqual(mentee["leetcode_stats"]["hard"], 158)
            self.assertNotEqual(mentee["name"], "Mentor One")

    def test_05_options_detail_and_authorization_guard(self):
        p1, p2, p3 = self._patch_env()
        with p1, p2, p3:
            self.client.force_login(self.teacher_a)

            # Authorized mentee detail
            resp_ok = self.client.get(reverse("mentee_detail_api", args=[str(self.oid_a1)]))
            self.assertEqual(resp_ok.status_code, 200)
            m = resp_ok.json()["mentee"]
            self.assertEqual(m["name"], "Zoya Khan")
            self.assertEqual(m["email"], "zoya@example.com")
            self.assertEqual(m["phone"], "9876500001")
            self.assertEqual(m["usn"], "1JS23IS099")
            self.assertEqual(m["address"], "Jayanagar, Bengaluru")
            self.assertEqual(m["photo"], "https://example.com/zoya.jpg")

            # Unauthorized cross-mentor detail blocked
            resp_forbidden = self.client.get(reverse("mentee_detail_api", args=[str(self.oid_b1)]))
            self.assertEqual(resp_forbidden.status_code, 403)

    def test_06_delete_mentee_only_removes_owned_mentee_preserves_user_account(self):
        p1, p2, p3 = self._patch_env()
        with p1, p2, p3:
            self.client.force_login(self.teacher_a)

            # Cross-mentor delete blocked
            resp_forbidden = self.client.post(reverse("mentee_delete_api", args=[str(self.oid_b1)]))
            self.assertEqual(resp_forbidden.status_code, 403)
            self.assertIsNotNone(self.mentees_coll.find_one({"_id": self.oid_b1}))

            # Authorized delete removes ONLY mentee assignment record
            resp_del = self.client.post(reverse("mentee_delete_api", args=[str(self.oid_a2)]))
            self.assertEqual(resp_del.status_code, 200)
            self.assertIsNone(self.mentees_coll.find_one({"_id": self.oid_a2}))

            # Student's Django User & Mongo user.users records MUST remain intact
            self.assertTrue(User.objects.filter(id=self.student_user.id).exists())
            self.assertIsNotNone(self.users_coll.find_one({"userid": self.student_user.id}))

    def test_07_leetcode_refresh_caches_and_preserves_valid_cache_on_failure(self):
        p1, p2, p3 = self._patch_env()
        with p1, p2, p3:
            self.client.force_login(self.teacher_a)

            # 1. Valid GraphQL response updates Ananya's existing cache without duplicate doc
            fake_payload = json.dumps({
                "data": {
                    "matchedUser": {
                        "username": "ananya_lc",
                        "submitStats": {
                            "acSubmissionNum": [
                                {"difficulty": "All", "count": 175},
                                {"difficulty": "Easy", "count": 95},
                                {"difficulty": "Medium", "count": 65},
                                {"difficulty": "Hard", "count": 15},
                            ]
                        },
                    }
                }
            }).encode("utf-8")
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = fake_payload
            mock_resp.__enter__ = lambda s: s
            mock_resp.__exit__ = lambda s, *a: False

            with patch("accounts.services.mentee_service.urlopen", return_value=mock_resp):
                summary = refresh_due_leetcode_stats(hours=12)
                # Zoya skipped (2h < 12h), Ananya (20h >= 12h) + Other Teacher Student (uncached) refreshed
                self.assertEqual(summary["checked"], 3)
                self.assertEqual(summary["skipped_fresh"], 1)
                self.assertEqual(summary["refreshed"], 2)

            ananya_docs = self.leetcode_coll.find({"mentee_id": self.oid_a2})
            self.assertEqual(len(ananya_docs), 1)
            self.assertEqual(ananya_docs[0]["total_solved"], 175)

            # 2. Failed upstream request preserves valid cached stats (175)
            with patch("accounts.services.mentee_service.urlopen", side_effect=TimeoutError("LeetCode down")):
                resp_fail = self.client.post(
                    reverse("mentee_leetcode_refresh_api", args=[str(self.oid_a2)])
                )
                self.assertEqual(resp_fail.status_code, 502)

            still_cached = self.leetcode_coll.find_one({"mentee_id": self.oid_a2})
            self.assertEqual(still_cached["total_solved"], 175)
