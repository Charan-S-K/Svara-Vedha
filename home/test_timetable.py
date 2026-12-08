"""
Test Suite for Profile Add / Edit Timetable Feature.

Verifies:
1. Environment variable resolution (TIME_DATABASE / TIME_COLLECTION).
2. Dynamic Profile Page button text (Add Timetable vs Edit Timetable).
3. Unauthenticated request rejection (401).
4. New timetable insertion with ascending integer arrays and empty [] defaults.
5. Trusted user_id and name retrieval from existing users collection (ignoring spoofed body fields).
6. Existing timetable retrieval and in-place update preserving _id without duplicates.
7. Validation rejection of non-integers, out-of-range periods, and missing weekdays.
8. Preservation of existing Profile Page functionality.
"""

import json
import os
from unittest.mock import MagicMock, patch
from django.contrib.auth.models import User
from django.test import Client, TestCase
from django.urls import reverse

from accounts.services.timetable_service import (
    TimetableConfigurationError,
    get_timetable_collection_name,
    get_timetable_db_name,
)


class InMemoryCollection:
    """Minimal in-memory MongoDB collection double supporting _id preservation."""

    def __init__(self, initial_docs=None):
        self.docs = list(initial_docs or [])
        self._seq = 1

    def index_information(self):
        return {"user_id_1": {"key": [("user_id", 1)], "unique": True}}

    def create_index(self, *args, **kwargs):
        return "user_id_1"

    def find_one(self, filter_doc=None, projection=None):
        filter_doc = filter_doc or {}
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in filter_doc.items()):
                if projection:
                    out = {}
                    include_keys = [k for k, val in projection.items() if val == 1]
                    for k in include_keys:
                        if k in doc:
                            out[k] = doc[k]
                    if projection.get("_id", 1) != 0 and "_id" in doc:
                        out["_id"] = doc["_id"]
                    return out
                return dict(doc)
        return None

    def update_one(self, filter_doc, update_doc, upsert=False):
        res = MagicMock()
        target = None
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in filter_doc.items()):
                target = doc
                break

        set_fields = update_doc.get("$set", {})
        if target is not None:
            target.update(set_fields)
            res.matched_count = 1
            res.modified_count = 1
            res.upserted_id = None
            return res

        if upsert:
            oid = f"obj_{self._seq}"
            self._seq += 1
            new_doc = {"_id": oid}
            new_doc.update(set_fields)
            self.docs.append(new_doc)
            res.matched_count = 0
            res.modified_count = 0
            res.upserted_id = oid
            return res

        res.matched_count = 0
        res.modified_count = 0
        res.upserted_id = None
        return res


class InMemoryMongoClient:
    """In-memory MongoClient double keyed by database and collection name."""

    def __init__(self, dbs):
        self._dbs = dbs

    def __getitem__(self, db_name):
        return self._dbs.setdefault(db_name, {})


class TimetableFeatureTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.user = User.objects.create_user(
            username="charan@example.com",
            email="charan@example.com",
            password="StrongPassword123!",
            first_name="Charan Tej S K",
        )
        self.users_coll = InMemoryCollection([
            {"_id": "u_doc_1", "userid": self.user.id, "name": "Charan Tej S K"}
        ])
        self.timetable_coll = InMemoryCollection()

    def _patch_mongo(self):
        db_name = get_timetable_db_name()
        coll_name = get_timetable_collection_name()
        mock_client = InMemoryMongoClient({
            db_name: {coll_name: self.timetable_coll},
        })
        p_client = patch(
            "accounts.services.timetable_service.get_mongo_client",
            return_value=mock_client,
        )
        p_users = patch(
            "accounts.services.timetable_service.get_user_sync_collection",
            return_value=self.users_coll,
        )
        p_face = patch(
            "accounts.services.get_face_storage",
            side_effect=Exception("Skip face check in unit test"),
        )
        return p_client, p_users, p_face

    def test_01_env_vars_used_and_error_when_missing(self):
        self.assertEqual(get_timetable_db_name(), os.getenv("TIME_DATABASE"))
        self.assertEqual(get_timetable_collection_name(), os.getenv("TIME_COLLECTION"))

        with patch.dict(os.environ, {"TIME_DATABASE": ""}), patch(
            "accounts.services.timetable_service.settings"
        ) as mock_settings:
            mock_settings.TIME_DATABASE = None
            with self.assertRaises(TimetableConfigurationError):
                get_timetable_db_name()

    def test_02_unauthenticated_timetable_api_rejected(self):
        url = reverse("profile_timetable_api")
        resp_get = self.client.get(url)
        resp_post = self.client.post(
            url,
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp_get.status_code, 401)
        self.assertEqual(resp_post.status_code, 401)

    def test_03_new_user_sees_add_timetable_button_and_can_create(self):
        p_client, p_users, p_face = self._patch_mongo()
        with p_client, p_users, p_face:
            self.client.force_login(self.user)

            # 1. Profile shows "Add Timetable" below "Edit Profile"
            profile_resp = self.client.get(reverse("profile"))
            self.assertEqual(profile_resp.status_code, 200)
            html = profile_resp.content.decode("utf-8")
            self.assertIn("Edit Profile", html)
            self.assertIn("Add Timetable", html)
            self.assertIn('data-has-timetable="false"', html)
            self.assertIn("Change Password", html)
            self.assertIn("Delete Account", html)

            # 2. Save new timetable (unsorted periods + spoofed client identity fields)
            payload = {
                "user_id": 999999,
                "name": "Spoofed Name",
                "mon": [8, 1, 4, 4],
                "tues": [3, 2],
                "wed": [7, 1, 5, 2],
                "thurs": [5, 3],
                "fri": [8, 1],
                "sat": [],
            }
            save_resp = self.client.post(
                reverse("profile_timetable_api"),
                data=json.dumps(payload),
                content_type="application/json",
            )
            self.assertEqual(save_resp.status_code, 200)
            data = save_resp.json()
            self.assertTrue(data["success"])
            self.assertEqual(data["action"], "created")
            self.assertEqual(
                data["timetable"],
                {
                    "mon": [1, 4, 8],
                    "tues": [2, 3],
                    "wed": [1, 2, 5, 7],
                    "thurs": [3, 5],
                    "fri": [1, 8],
                    "sat": [],
                },
            )

            # 3. Inspect inserted MongoDB document strictly
            self.assertEqual(len(self.timetable_coll.docs), 1)
            stored = self.timetable_coll.docs[0]
            self.assertEqual(
                set(stored.keys()),
                {"_id", "name", "mon", "tues", "wed", "thurs", "fri", "sat", "user_id"},
            )
            self.assertEqual(stored["user_id"], self.user.id)
            self.assertEqual(stored["name"], "Charan Tej S K")
            self.assertEqual(stored["mon"], [1, 4, 8])
            self.assertEqual(stored["sat"], [])

            # 4. Reload profile -> button dynamically displays "Edit Timetable"
            profile_resp_after = self.client.get(reverse("profile"))
            html_after = profile_resp_after.content.decode("utf-8")
            self.assertIn("Edit Timetable", html_after)
            self.assertIn('data-has-timetable="true"', html_after)

    def test_04_existing_user_retrieval_and_in_place_update_no_duplicates(self):
        initial_doc = {
            "_id": "existing_obj_id_123",
            "name": "Charan Tej S K",
            "mon": [1, 3, 7],
            "tues": [3, 6, 8],
            "wed": [1, 2, 4, 6],
            "thurs": [2, 3, 4, 5, 6],
            "fri": [1, 4],
            "sat": [],
            "user_id": self.user.id,
        }
        self.timetable_coll.docs.append(initial_doc)

        p_client, p_users, p_face = self._patch_mongo()
        with p_client, p_users, p_face:
            self.client.force_login(self.user)

            # 1. GET retrieves existing selections
            get_resp = self.client.get(reverse("profile_timetable_api"))
            self.assertEqual(get_resp.status_code, 200)
            get_data = get_resp.json()
            self.assertTrue(get_data["has_timetable"])
            self.assertEqual(get_data["timetable"]["mon"], [1, 3, 7])
            self.assertEqual(get_data["timetable"]["sat"], [])

            # 2. POST updates existing document preserving _id and avoiding duplicates
            updated_payload = {
                "mon": [2, 5],
                "tues": [],
                "wed": [8, 4],
                "thurs": [1],
                "fri": [6, 7],
                "sat": [3],
            }
            post_resp = self.client.post(
                reverse("profile_timetable_api"),
                data=json.dumps(updated_payload),
                content_type="application/json",
            )
            self.assertEqual(post_resp.status_code, 200)
            post_data = post_resp.json()
            self.assertEqual(post_data["action"], "updated")

            self.assertEqual(len(self.timetable_coll.docs), 1)
            updated_doc = self.timetable_coll.docs[0]
            self.assertEqual(updated_doc["_id"], "existing_obj_id_123")
            self.assertEqual(updated_doc["mon"], [2, 5])
            self.assertEqual(updated_doc["tues"], [])
            self.assertEqual(updated_doc["wed"], [4, 8])
            self.assertEqual(updated_doc["sat"], [3])

    def test_05_validation_rejects_invalid_period_types_ranges_and_missing_days(self):
        p_client, p_users, p_face = self._patch_mongo()
        with p_client, p_users, p_face:
            self.client.force_login(self.user)
            url = reverse("profile_timetable_api")

            # String instead of integer
            r1 = self.client.post(
                url,
                data=json.dumps({
                    "mon": ["1"],
                    "tues": [],
                    "wed": [],
                    "thurs": [],
                    "fri": [],
                    "sat": [],
                }),
                content_type="application/json",
            )
            self.assertEqual(r1.status_code, 400)

            # Out-of-range period (9)
            r2 = self.client.post(
                url,
                data=json.dumps({
                    "mon": [9],
                    "tues": [],
                    "wed": [],
                    "thurs": [],
                    "fri": [],
                    "sat": [],
                }),
                content_type="application/json",
            )
            self.assertEqual(r2.status_code, 400)

            # Missing weekday
            r3 = self.client.post(
                url,
                data=json.dumps({
                    "mon": [1],
                    "tues": [],
                }),
                content_type="application/json",
            )
            self.assertEqual(r3.status_code, 400)

            # Tick symbol rejected
            r4 = self.client.post(
                url,
                data=json.dumps({
                    "mon": ["✓"],
                    "tues": [],
                    "wed": [],
                    "thurs": [],
                    "fri": [],
                    "sat": [],
                }),
                content_type="application/json",
            )
            self.assertEqual(r4.status_code, 400)
            self.assertEqual(len(self.timetable_coll.docs), 0)
