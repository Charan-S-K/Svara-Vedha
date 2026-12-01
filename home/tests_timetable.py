import json
import os
from django.conf import settings
from django.test import TestCase, Client
from django.contrib.auth.models import User
from home.services.timetable_service import (
    validate_timetable_payload,
    get_user_timetable,
    save_user_timetable,
)

class TimetableBackendTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._orig_db = getattr(settings, "TIMETABLE_CACHE_DB", "local_timetable.sqlite3")
        settings.TIMETABLE_CACHE_DB = "test_timetable_cache.sqlite3"

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        settings.TIMETABLE_CACHE_DB = cls._orig_db
        test_db_path = os.path.join(getattr(settings, "BASE_DIR", os.getcwd()), "test_timetable_cache.sqlite3")
        if os.path.exists(test_db_path):
            try:
                os.remove(test_db_path)
            except Exception:
                pass

    def setUp(self):
        self.user1 = User.objects.create_user(
            username="charan_test",
            email="charan@example.com",
            first_name="Charan",
            last_name="Tej S K"
        )
        self.user2 = User.objects.create_user(
            username="dhyan_test",
            email="dhyan@example.com",
            first_name="Dhyan",
            last_name="K"
        )
        self.client1 = Client()
        self.client1.force_login(self.user1)

        self.client2 = Client()
        self.client2.force_login(self.user2)

    def test_validation_success(self):
        valid_payload = {
            "mon": [1, 2, 3],
            "tues": [1, 2, 3],
            "wed": [2, 4],
            "thurs": [1, 2, 3, 4, 5],
            "fri": [1, 2],
            "sat": []
        }
        is_valid, err, cleaned = validate_timetable_payload(valid_payload)
        self.assertTrue(is_valid)
        self.assertIsNone(err)
        self.assertEqual(cleaned["wed"], [2, 4])
        self.assertEqual(cleaned["sat"], [])

    def test_validation_rejects_unknown_days(self):
        payload = {"monday": [1, 2], "mon": [1, 2]}
        is_valid, err, _ = validate_timetable_payload(payload)
        self.assertFalse(is_valid)
        self.assertIn("Unknown day key", err)

    def test_validation_rejects_out_of_range_period(self):
        payload = {"mon": [0, 1, 2]}
        is_valid, err, _ = validate_timetable_payload(payload)
        self.assertFalse(is_valid)
        self.assertIn("out of range", err)

        payload2 = {"mon": [1, 8]}
        is_valid2, err2, _ = validate_timetable_payload(payload2)
        self.assertFalse(is_valid2)
        self.assertIn("out of range", err2)

    def test_validation_rejects_duplicates(self):
        payload = {"mon": [1, 2, 2]}
        is_valid, err, _ = validate_timetable_payload(payload)
        self.assertFalse(is_valid)
        self.assertIn("Duplicate period", err)

    def test_validation_rejects_unsorted_arrays(self):
        payload = {"mon": [3, 1, 2]}
        is_valid, err, _ = validate_timetable_payload(payload)
        self.assertFalse(is_valid)
        self.assertIn("must be sorted in ascending order", err)

    def _make_fake_mongo_client(self):
        from unittest.mock import MagicMock
        store = {}

        class FakeResult:
            def __init__(self, acknowledged=True, matched_count=0, modified_count=0, upserted_id=None):
                self.acknowledged = acknowledged
                self.matched_count = matched_count
                self.modified_count = modified_count
                self.upserted_id = upserted_id

        class FakeCollection:
            def create_index(self, *args, **kwargs):
                return "user_id_1"

            def find_one(self, query, projection=None):
                uid = query.get("user_id")
                doc = store.get(uid)
                if not doc:
                    return None
                if projection:
                    return {k: v for k, v in doc.items() if k in projection}
                return dict(doc)

            def update_one(self, query, update, upsert=False):
                uid = query.get("user_id")
                payload = dict(update.get("$set", {}))
                if uid in store:
                    existing = store[uid]
                    changed = any(existing.get(k) != payload.get(k) for k in payload)
                    existing.update(payload)
                    return FakeResult(
                        acknowledged=True,
                        matched_count=1,
                        modified_count=1 if changed else 0,
                        upserted_id=None,
                    )
                if upsert:
                    payload["_id"] = f"fake_oid_{uid}"
                    store[uid] = payload
                    return FakeResult(
                        acknowledged=True,
                        matched_count=0,
                        modified_count=0,
                        upserted_id=payload["_id"],
                    )
                return FakeResult(acknowledged=True, matched_count=0, modified_count=0)

        col = FakeCollection()
        db = MagicMock()
        db.__getitem__.return_value = col
        client = MagicMock()
        client.__getitem__.return_value = db
        return client, store

    def test_save_and_get_user_timetable(self):
        from unittest.mock import patch
        fake_client, _ = self._make_fake_mongo_client()
        timetable_data = {
            "mon": [1, 2, 3],
            "tues": [1, 2, 3],
            "wed": [1, 2, 3, 4],
            "thurs": [1, 2, 3, 4, 5],
            "fri": [1, 2],
            "sat": []
        }
        with patch("accounts.services.mongo_connection.get_mongo_client", return_value=fake_client):
            # Save for user 1
            save_res = save_user_timetable(self.user1.id, "Charan Tej S K", timetable_data)
            self.assertEqual(save_res["status"], "success")
            self.assertTrue(save_res["acknowledged"])
            self.assertEqual(save_res["source"], "mongodb")
            self.assertEqual(save_res["data"]["user_id"], self.user1.id)
            self.assertEqual(save_res["data"]["mon"], [1, 2, 3])
            self.assertEqual(save_res["data"]["thurs"], [1, 2, 3, 4, 5])

            # Fetch for user 1
            fetch_res = get_user_timetable(self.user1.id, "Charan Tej S K")
            self.assertEqual(fetch_res["status"], "success")
            self.assertEqual(fetch_res["source"], "mongodb")
            self.assertEqual(fetch_res["data"]["user_id"], self.user1.id)
            self.assertEqual(fetch_res["data"]["name"], "Charan Tej S K")
            self.assertEqual(fetch_res["data"]["wed"], [1, 2, 3, 4])
            self.assertEqual(fetch_res["data"]["sat"], [])

    def test_update_existing_document_without_duplicate(self):
        from unittest.mock import patch
        fake_client, store = self._make_fake_mongo_client()
        timetable_v1 = {"mon": [1, 2], "tues": [], "wed": [], "thurs": [], "fri": [], "sat": []}
        with patch("accounts.services.mongo_connection.get_mongo_client", return_value=fake_client):
            r1 = save_user_timetable(self.user1.id, "Charan Tej S K", timetable_v1)
            self.assertTrue(r1["acknowledged"])
            self.assertIsNotNone(r1["upserted_id"])

            # Re-save identical data: matched_count=1, modified_count=0 must still succeed
            r_same = save_user_timetable(self.user1.id, "Charan Tej S K", timetable_v1)
            self.assertEqual(r_same["status"], "success")
            self.assertTrue(r_same["acknowledged"])
            self.assertEqual(r_same["matched_count"], 1)
            self.assertEqual(r_same["modified_count"], 0)

            # Update with new slots
            timetable_v2 = {"mon": [1, 2, 3, 5], "tues": [4], "wed": [], "thurs": [], "fri": [], "sat": []}
            save_res = save_user_timetable(self.user1.id, "Charan Tej S K", timetable_v2)
            self.assertEqual(save_res["matched_count"], 1)
            self.assertEqual(save_res["modified_count"], 1)
            self.assertEqual(save_res["data"]["mon"], [1, 2, 3, 5])
            self.assertEqual(save_res["data"]["tues"], [4])
            self.assertEqual(len(store), 1)

            # Verify updated fetch
            fetch_res = get_user_timetable(self.user1.id, "Charan Tej S K")
            self.assertEqual(fetch_res["data"]["mon"], [1, 2, 3, 5])

    def test_users_have_separate_timetables(self):
        from unittest.mock import patch
        fake_client, _ = self._make_fake_mongo_client()
        t1 = {"mon": [1, 2], "tues": [], "wed": [], "thurs": [], "fri": [], "sat": []}
        t2 = {"mon": [5, 6, 7], "tues": [1], "wed": [], "thurs": [], "fri": [], "sat": []}

        with patch("accounts.services.mongo_connection.get_mongo_client", return_value=fake_client):
            save_user_timetable(self.user1.id, "Charan", t1)
            save_user_timetable(self.user2.id, "Dhyan", t2)

            f1 = get_user_timetable(self.user1.id)
            f2 = get_user_timetable(self.user2.id)

            self.assertEqual(f1["data"]["mon"], [1, 2])
            self.assertEqual(f2["data"]["mon"], [5, 6, 7])
            self.assertNotEqual(f1["data"]["user_id"], f2["data"]["user_id"])

    def test_api_get_and_post(self):
        from unittest.mock import patch
        fake_client, _ = self._make_fake_mongo_client()
        with patch("accounts.services.mongo_connection.get_mongo_client", return_value=fake_client):
            # GET initial
            resp = self.client1.get("/dashboard/api/timetable/")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "success")

            # POST payload
            payload = {
                "mon": [1, 2],
                "tues": [3],
                "wed": [4, 5],
                "thurs": [6],
                "fri": [7],
                "sat": []
            }
            post_resp = self.client1.post(
                "/dashboard/api/timetable/",
                data=json.dumps(payload),
                content_type="application/json"
            )
            self.assertEqual(post_resp.status_code, 200)
            post_data = post_resp.json()
            self.assertEqual(post_data["status"], "success")
            self.assertTrue(post_data["acknowledged"])
            self.assertEqual(post_data["data"]["wed"], [4, 5])

            # Re-fetch via API to verify persistence
            resp_after = self.client1.get("/dashboard/api/timetable/")
            self.assertEqual(resp_after.status_code, 200)
            data_after = resp_after.json()
            self.assertEqual(data_after["data"]["mon"], [1, 2])
            self.assertEqual(data_after["data"]["fri"], [7])
            self.assertEqual(
                set(data_after["data"].keys()) - {"_id"},
                {"user_id", "name", "mon", "tues", "wed", "thurs", "fri", "sat"},
            )

    def test_mongodb_failure_returns_error_and_503_no_false_success(self):
        from unittest.mock import patch
        from accounts.services.mongo_connection import MongoConnectionError

        payload = {"mon": [1, 3], "tues": [], "wed": [], "thurs": [], "fri": [], "sat": []}
        with patch(
            "accounts.services.mongo_connection.get_mongo_client",
            side_effect=MongoConnectionError("MongoDB Atlas TLS connection rejected (TLSV1_ALERT_INTERNAL_ERROR)."),
        ):
            res = save_user_timetable(self.user1.id, "Charan", payload)
            self.assertEqual(res["status"], "error")
            self.assertFalse(res["acknowledged"])
            self.assertNotIn("saved successfully", res["message"].lower())

            post_resp = self.client1.post(
                "/dashboard/api/timetable/",
                data=json.dumps(payload),
                content_type="application/json",
            )
            self.assertEqual(post_resp.status_code, 503)
            post_data = post_resp.json()
            self.assertEqual(post_data["status"], "error")
            self.assertFalse(post_data["acknowledged"])

    def test_one_user_one_timetable_status_create_409_edit_and_isolation(self):
        from unittest.mock import patch
        fake_client, store = self._make_fake_mongo_client()
        with patch("accounts.services.mongo_connection.get_mongo_client", return_value=fake_client):
            # TEST 1: New user without a timetable -> exists: false
            s1 = self.client1.get("/dashboard/api/timetable/status/")
            self.assertEqual(s1.status_code, 200)
            self.assertEqual(s1.json(), {"exists": False})

            # TEST 2: Add timetable via POST -> creates 1 document, status becomes true
            p1 = {"mon": [1, 3], "tues": [2], "wed": [], "thurs": [], "fri": [], "sat": []}
            c_resp = self.client1.post(
                "/dashboard/api/timetable/",
                data=json.dumps(p1),
                content_type="application/json",
            )
            self.assertEqual(c_resp.status_code, 200)
            created_oid = c_resp.json()["data"]["_id"]
            self.assertEqual(len(store), 1)

            s1_after = self.client1.get("/dashboard/api/timetable/status/")
            self.assertEqual(s1_after.status_code, 200)
            self.assertEqual(s1_after.json(), {"exists": True})

            # TEST 5: Duplicate POST creation rejected with 409 Conflict
            dup_resp = self.client1.post(
                "/dashboard/api/timetable/",
                data=json.dumps({"mon": [7], "tues": [], "wed": [], "thurs": [], "fri": [], "sat": []}),
                content_type="application/json",
            )
            self.assertEqual(dup_resp.status_code, 409)
            self.assertEqual(dup_resp.json()["code"], "ALREADY_EXISTS")
            self.assertEqual(store[self.user1.id]["mon"], [1, 3])

            # TEST 3 & 4: Edit via PUT updates existing doc, preserves _id, no duplicate
            p2 = {"mon": [1, 2, 3], "tues": [2, 4], "wed": [], "thurs": [], "fri": [], "sat": []}
            u_resp = self.client1.put(
                "/dashboard/api/timetable/",
                data=json.dumps(p2),
                content_type="application/json",
            )
            self.assertEqual(u_resp.status_code, 200)
            self.assertEqual(u_resp.json()["data"]["_id"], created_oid)
            self.assertEqual(len(store), 1)

            # TEST 6: User 2 is isolated and still has exists: false
            s2 = self.client2.get("/dashboard/api/timetable/status/")
            self.assertEqual(s2.status_code, 200)
            self.assertEqual(s2.json(), {"exists": False})

            g2 = self.client2.get("/dashboard/api/timetable/")
            self.assertEqual(g2.status_code, 200)
            self.assertEqual(g2.json()["data"]["mon"], [])

    def test_status_api_error_returns_503(self):
        from unittest.mock import patch
        from accounts.services.mongo_connection import MongoConnectionError

        with patch(
            "accounts.services.mongo_connection.get_mongo_client",
            side_effect=MongoConnectionError("Timeout"),
        ):
            resp = self.client1.get("/dashboard/api/timetable/status/")
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["status"], "error")

    def test_env_var_resolution_for_mangodb_database_and_collection(self):
        from unittest.mock import patch
        from accounts.services.mongo_connection import get_mongo_uri
        from home.services.timetable_service import _get_timetable_db_and_collection

        with patch.dict(
            os.environ,
            {
                "MANGODB_URI": "mongodb+srv://test:test@cluster.example.com/",
                "DATABASE": "custom_timetable_db",
                "COLLECTION": "custom_table_col",
            },
            clear=False,
        ):
            self.assertEqual(get_mongo_uri(), "mongodb+srv://test:test@cluster.example.com/")
            db_name, col_name = _get_timetable_db_and_collection()
            self.assertEqual(db_name, "custom_timetable_db")
            self.assertEqual(col_name, "custom_table_col")

