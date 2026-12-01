"""
Weekly Academic Timetable Service for MongoDB integration.

Database: time_table
Collection: table

Document schema:
{
  "_id": ObjectId("..."),
  "name": "...",
  "mon": [1, 2, 3],
  "tues": [1, 2, 3],
  "wed": [1, 2, 3, 4],
  "thurs": [1, 2, 3, 4, 5],
  "fri": [1, 2],
  "sat": [],
  "user_id": 9
}
"""

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union
from django.conf import settings

logger = logging.getLogger(__name__)

VALID_DAYS = ["mon", "tues", "wed", "thurs", "fri", "sat"]
MIN_PERIOD = 1
MAX_PERIOD = 7
_TIMETABLE_INDEX_ENSURED = False


def _get_timetable_db_and_collection() -> Tuple[str, str]:
    """Resolve MongoDB database and collection names from environment variables."""
    db_name = os.getenv("DATABASE") or getattr(settings, "TIMETABLE_DATABASE", None) or "time_table"
    col_name = os.getenv("COLLECTION") or getattr(settings, "TIMETABLE_COLLECTION", None) or "table"
    return db_name, col_name


def _get_local_db_path() -> str:
    """Get path to local SQLite cache for timetable resilience."""
    base_dir = getattr(settings, "BASE_DIR", os.getcwd())
    db_name = getattr(settings, "TIMETABLE_CACHE_DB", "local_timetable.sqlite3")
    return os.path.join(base_dir, db_name)


def _init_local_db():
    """Ensure local timetable cache table exists."""
    db_path = _get_local_db_path()
    try:
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS timetable_cache (
                    user_id INTEGER PRIMARY KEY,
                    doc_json TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
    except Exception as e:
        logger.warning("Failed to initialize local timetable SQLite cache: %s", e)


def _save_local_cache(user_id: int, doc_dict: Dict[str, Any]):
    """Persist copy to local SQLite cache."""
    _init_local_db()
    db_path = _get_local_db_path()
    try:
        clean_doc = dict(doc_dict)
        clean_doc.pop("_id", None)
        if isinstance(clean_doc.get("updated_at"), datetime):
            clean_doc["updated_at"] = clean_doc["updated_at"].isoformat()

        doc_json = json.dumps(clean_doc)
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                INSERT INTO timetable_cache (user_id, doc_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    doc_json = excluded.doc_json,
                    updated_at = CURRENT_TIMESTAMP
            """, (int(user_id), doc_json))
            conn.commit()
    except Exception as e:
        logger.warning("Error saving to local timetable cache: %s", e)


def _get_local_cache(user_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve document from local SQLite cache."""
    _init_local_db()
    db_path = _get_local_db_path()
    try:
        with sqlite3.connect(db_path) as conn:
            cur = conn.execute(
                "SELECT doc_json FROM timetable_cache WHERE user_id = ?",
                (int(user_id),)
            )
            row = cur.fetchone()
            if row and row[0]:
                return json.loads(row[0])
    except Exception as e:
        logger.warning("Error reading from local timetable cache: %s", e)
    return None


def _format_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Clean MongoDB document for JSON response."""
    result = {
        "user_id": int(doc.get("user_id", 0)),
        "name": str(doc.get("name", "")),
        "mon": list(doc.get("mon", [])),
        "tues": list(doc.get("tues", [])),
        "wed": list(doc.get("wed", [])),
        "thurs": list(doc.get("thurs", [])),
        "fri": list(doc.get("fri", [])),
        "sat": list(doc.get("sat", [])),
    }
    if "_id" in doc:
        result["_id"] = str(doc["_id"])
    return result


def validate_timetable_payload(data: Any) -> Tuple[bool, Optional[str], Optional[Dict[str, List[int]]]]:
    """
    Validate timetable payload according to strict rules:
    - Must be a dictionary.
    - Day keys must be a subset of VALID_DAYS.
    - No unknown keys allowed.
    - Each day's value must be a list of integers between 1 and 7.
    - No duplicates.
    - Sorted in ascending order.
    - Empty arrays supported.
    """
    if not isinstance(data, dict):
        return False, "Payload must be a JSON object.", None

    cleaned: Dict[str, List[int]] = {}

    for k in data.keys():
        if k not in VALID_DAYS:
            return False, f"Unknown day key '{k}'. Allowed keys: {', '.join(VALID_DAYS)}.", None

    for day in VALID_DAYS:
        val = data.get(day, [])
        if not isinstance(val, list):
            return False, f"Day '{day}' must be an array of integers.", None

        int_list: List[int] = []
        for item in val:
            if not isinstance(item, int) or isinstance(item, bool):
                return False, f"Invalid period '{item}' in day '{day}'. Periods must be integers.", None
            if item < MIN_PERIOD or item > MAX_PERIOD:
                return False, f"Period '{item}' in day '{day}' is out of range. Must be between {MIN_PERIOD} and {MAX_PERIOD}.", None
            if item in int_list:
                return False, f"Duplicate period '{item}' found in day '{day}'.", None
            int_list.append(item)

        sorted_list = sorted(int_list)
        if int_list != sorted_list:
            return False, f"Periods for day '{day}' must be sorted in ascending order.", None

        cleaned[day] = sorted_list

    return True, None, cleaned


def check_user_timetable_exists(user_id: int) -> Dict[str, Any]:
    """
    Check whether a timetable document exists in MongoDB for the given user_id.
    Never assumes 'exists=False' when MongoDB is unreachable.
    """
    int_user_id = int(user_id)
    try:
        from accounts.services.mongo_connection import get_mongo_client, MongoConnectionError
        client = get_mongo_client(timeout_ms=15000)
        db_name, col_name = _get_timetable_db_and_collection()
        col = client[db_name][col_name]
        doc = col.find_one({"user_id": int_user_id}, {"_id": 1})
        return {
            "status": "success",
            "exists": doc is not None,
        }
    except MongoConnectionError as e:
        logger.error("MongoDB connection error during status check for user %s: %s", int_user_id, e)
        return {
            "status": "error",
            "message": f"Database connection failed: {str(e)}",
        }
    except Exception as e:
        logger.exception("MongoDB status check for user %s failed (%s): %s", int_user_id, type(e).__name__, e)
        return {
            "status": "error",
            "message": f"Failed to check timetable status ({type(e).__name__}).",
        }


def get_user_timetable(user_id: int, user_name: str = "") -> Dict[str, Any]:
    """
    Fetch the timetable document for the given user_id from MongoDB 'time_table.table'.
    Falls back to local cache or default empty timetable.
    """
    int_user_id = int(user_id)
    mongo_attempted = False
    mongo_error_msg = None

    try:
        from accounts.services.mongo_connection import get_mongo_client
        mongo_attempted = True
        client = get_mongo_client(timeout_ms=15000)
        db_name, col_name = _get_timetable_db_and_collection()
        db = client[db_name]
        col = db[col_name]

        doc = col.find_one({"user_id": int_user_id})
        if doc:
            _save_local_cache(int_user_id, doc)
            formatted = _format_doc(doc)
            return {
                "status": "success",
                "source": "mongodb",
                "data": formatted,
            }
        # MongoDB succeeded and confirmed no document exists for this user
        return {
            "status": "success",
            "source": "default",
            "data": {
                "user_id": int_user_id,
                "name": user_name,
                "mon": [],
                "tues": [],
                "wed": [],
                "thurs": [],
                "fri": [],
                "sat": [],
            },
        }
    except Exception as e:
        mongo_error_msg = str(e)
        logger.warning("MongoDB read for user %s failed: %s", int_user_id, e)

    # Check local cache ONLY when MongoDB is unreachable
    cached = _get_local_cache(int_user_id)
    if cached:
        formatted = _format_doc(cached)
        res = {
            "status": "success",
            "source": "local_cache",
            "data": formatted,
        }
        if mongo_attempted and mongo_error_msg:
            res["mongo_status"] = f"Offline/unreachable: {mongo_error_msg}"
        return res

    # Default empty structure
    default_doc = {
        "user_id": int_user_id,
        "name": user_name,
        "mon": [],
        "tues": [],
        "wed": [],
        "thurs": [],
        "fri": [],
        "sat": [],
    }
    return {
        "status": "success",
        "source": "default",
        "data": default_doc,
    }


def save_user_timetable(
    user_id: int,
    user_name: str,
    timetable_data: Dict[str, List[int]],
    mode: str = "upsert",
) -> Dict[str, Any]:
    """
    Create or update the user's timetable document in MongoDB.
    mode='create': rejects if a document already exists for user_id (ALREADY_EXISTS -> HTTP 409).
    mode='update': updates existing document for user_id without creating a duplicate, preserving _id.
    mode='upsert': creates or updates (for backward-compatible internal callers).
    """
    global _TIMETABLE_INDEX_ENSURED
    int_user_id = int(user_id)

    doc_payload = {
        "user_id": int_user_id,
        "name": user_name,
        "mon": sorted(list(set(timetable_data.get("mon", [])))),
        "tues": sorted(list(set(timetable_data.get("tues", [])))),
        "wed": sorted(list(set(timetable_data.get("wed", [])))),
        "thurs": sorted(list(set(timetable_data.get("thurs", [])))),
        "fri": sorted(list(set(timetable_data.get("fri", [])))),
        "sat": sorted(list(set(timetable_data.get("sat", [])))),
    }

    # Attempt MongoDB persistence
    try:
        from accounts.services.mongo_connection import get_mongo_client, MongoConnectionError
        client = get_mongo_client(timeout_ms=15000)
        db_name, col_name = _get_timetable_db_and_collection()
        db = client[db_name]
        col = db[col_name]

        # Ensure partial unique index on numeric user_id once per process (ignores legacy user_id: null docs)
        if not _TIMETABLE_INDEX_ENSURED:
            try:
                col.create_index(
                    "user_id",
                    unique=True,
                    partialFilterExpression={"user_id": {"$type": "number"}},
                    background=True,
                )
            except Exception as idx_err:
                logger.warning("Could not ensure user_id index on %s.%s: %s", db_name, col_name, idx_err)
            _TIMETABLE_INDEX_ENSURED = True

        if mode == "create":
            existing = col.find_one({"user_id": int_user_id}, {"_id": 1})
            if existing is not None:
                return {
                    "status": "error",
                    "code": "ALREADY_EXISTS",
                    "source": "mongodb",
                    "acknowledged": False,
                    "message": "A timetable already exists for your account. Please use Edit Time Table.",
                }
            res = col.update_one(
                {"user_id": int_user_id},
                {"$set": doc_payload},
                upsert=True,
            )
        elif mode == "update":
            res = col.update_one(
                {"user_id": int_user_id},
                {"$set": doc_payload},
                upsert=False,
            )
            if getattr(res, "matched_count", 0) == 0:
                return {
                    "status": "error",
                    "code": "NOT_FOUND",
                    "source": "mongodb",
                    "acknowledged": False,
                    "message": "No existing timetable found for your account. Please use Add Time Table.",
                }
        else:
            res = col.update_one(
                {"user_id": int_user_id},
                {"$set": doc_payload},
                upsert=True,
            )

        if not getattr(res, "acknowledged", False):
            raise RuntimeError("MongoDB write operation was not acknowledged by the server.")

        # Always persist locally only after MongoDB acknowledges
        _save_local_cache(int_user_id, doc_payload)

        # Retrieve saved document to confirm persistence (non-fatal if readback times out)
        try:
            updated_doc = col.find_one({"user_id": int_user_id}) or doc_payload
        except Exception as read_err:
            logger.warning("Post-save readback for user %s failed after acknowledged write: %s", int_user_id, read_err)
            updated_doc = doc_payload

        if res.upserted_id is not None:
            msg = "Timetable created successfully in MongoDB."
        elif res.matched_count == 1 and res.modified_count == 0:
            msg = "Timetable verified in MongoDB (no changes needed)."
        else:
            msg = "Timetable updated successfully in MongoDB."

        return {
            "status": "success",
            "source": "mongodb",
            "acknowledged": True,
            "matched_count": res.matched_count,
            "modified_count": res.modified_count,
            "upserted_id": str(res.upserted_id) if res.upserted_id else None,
            "data": _format_doc(updated_doc),
            "message": msg,
        }

    except MongoConnectionError as e:
        logger.error("MongoDB connection error during timetable save for user %s: %s", int_user_id, e)
        return {
            "status": "error",
            "source": "mongodb",
            "acknowledged": False,
            "message": f"Database connection failed: {str(e)}",
        }
    except Exception as e:
        logger.exception("MongoDB update for user %s failed (%s): %s", int_user_id, type(e).__name__, e)
        return {
            "status": "error",
            "source": "mongodb",
            "acknowledged": False,
            "message": f"Failed to save timetable to MongoDB ({type(e).__name__}). Please verify database connectivity and try again.",
        }
