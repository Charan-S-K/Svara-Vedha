"""
Timetable Storage Service for SVARAABHAVA Profile Page.

Stores and retrieves each authenticated user's weekly schedule (periods 1-8 across
Monday through Saturday) in MongoDB using the configured TIME_DATABASE and
TIME_COLLECTION environment variables.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple
from django.conf import settings
from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from .mongo_connection import MongoConnectionError, get_mongo_client
from .user_sync import get_user_sync_collection

logger = logging.getLogger(__name__)

_TIMETABLE_INDEX_ENSURED: set = set()

TIMETABLE_DAYS: Tuple[str, ...] = ("mon", "tues", "wed", "thurs", "fri", "sat")
MIN_PERIOD = 1
MAX_PERIOD = 8


class TimetableValidationError(ValueError):
    """Raised when submitted timetable data fails schema or range validation."""


class TimetableConfigurationError(RuntimeError):
    """Raised when TIME_DATABASE or TIME_COLLECTION is missing."""


def get_timetable_db_name() -> str:
    """Resolve the timetable MongoDB database name from TIME_DATABASE."""
    db_name = os.getenv("TIME_DATABASE") or getattr(settings, "TIME_DATABASE", None)
    if not db_name or not str(db_name).strip():
        raise TimetableConfigurationError(
            "TIME_DATABASE environment variable is not configured."
        )
    return str(db_name).strip()


def get_timetable_collection_name() -> str:
    """Resolve the timetable MongoDB collection name from TIME_COLLECTION."""
    coll_name = os.getenv("TIME_COLLECTION") or getattr(settings, "TIME_COLLECTION", None)
    if not coll_name or not str(coll_name).strip():
        raise TimetableConfigurationError(
            "TIME_COLLECTION environment variable is not configured."
        )
    return str(coll_name).strip()


def get_timetable_collection(client: Optional[MongoClient] = None) -> Collection:
    """Return the PyMongo Collection for user timetables."""
    if client is None:
        client = get_mongo_client()
    return client[get_timetable_db_name()][get_timetable_collection_name()]


def ensure_timetable_indexes(collection: Optional[Collection] = None) -> None:
    """
    Ensure a partial unique index on numeric user_id exists without conflicting
    with any pre-existing index or stub documents.
    """
    try:
        if collection is None:
            collection = get_timetable_collection()
        is_real_coll = isinstance(collection, Collection)
        cache_key = (id(collection.database.client), collection.full_name) if is_real_coll else None
        if cache_key is not None and cache_key in _TIMETABLE_INDEX_ENSURED:
            return
        existing_indexes = collection.index_information()
        for info in existing_indexes.values():
            keys = info.get("key") or []
            if keys == [("user_id", 1)] or keys == [("user_id", ASCENDING)]:
                if cache_key is not None:
                    _TIMETABLE_INDEX_ENSURED.add(cache_key)
                return
        collection.create_index(
            [("user_id", ASCENDING)],
            unique=True,
            partialFilterExpression={"user_id": {"$type": "number"}},
            background=True,
        )
        if cache_key is not None:
            _TIMETABLE_INDEX_ENSURED.add(cache_key)
    except Exception as exc:
        logger.warning("Could not verify/create timetable user_id index: %s", exc)


def get_authenticated_user_record(
    auth_user: Any,
    client: Optional[MongoClient] = None,
) -> Tuple[int, str]:
    """
    Retrieve the authenticated user's user_id and name from the existing
    users collection ('user.users'). Never uses client-supplied user IDs or names.
    """
    if auth_user is None or not getattr(auth_user, "is_authenticated", False):
        raise PermissionError("Authentication required to access timetable.")

    user_id = int(auth_user.id)
    users_coll = get_user_sync_collection(client=client)
    user_doc = users_coll.find_one(
        {"userid": user_id},
        {"_id": 0, "userid": 1, "name": 1},
    )

    if user_doc and user_doc.get("userid") is not None:
        resolved_id = int(user_doc["userid"])
        resolved_name = str(user_doc.get("name") or "").strip()
        if resolved_name:
            return resolved_id, resolved_name

    # Fallback to authenticated Django user record if Mongo users doc has no name yet
    first_name = str(getattr(auth_user, "first_name", "") or "").strip()
    last_name = str(getattr(auth_user, "last_name", "") or "").strip()
    full_name = f"{first_name} {last_name}".strip()
    fallback_name = (
        first_name
        or full_name
        or str(getattr(auth_user, "username", "") or "").strip()
    )
    return user_id, fallback_name


def normalize_period_list(periods: Any, day_key: str) -> List[int]:
    """Validate and sort a single day's period numbers into ascending integers."""
    if not isinstance(periods, list):
        raise TimetableValidationError(
            f"Day '{day_key}' must be a list of period integers."
        )

    cleaned: List[int] = []
    for item in periods:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TimetableValidationError(
                f"Period values for '{day_key}' must be integers between {MIN_PERIOD} and {MAX_PERIOD}."
            )
        if item < MIN_PERIOD or item > MAX_PERIOD:
            raise TimetableValidationError(
                f"Period {item} for '{day_key}' is out of range ({MIN_PERIOD}-{MAX_PERIOD})."
            )
        cleaned.append(item)

    return sorted(set(cleaned))


def validate_and_normalize_timetable(payload: Any) -> Dict[str, List[int]]:
    """
    Validate that all six weekday arrays are present and normalize each into
    a sorted ascending list of integer period numbers (1-8).
    """
    if not isinstance(payload, dict):
        raise TimetableValidationError("Timetable payload must be a JSON object.")

    missing_days = [day for day in TIMETABLE_DAYS if day not in payload]
    if missing_days:
        raise TimetableValidationError(
            f"Missing required weekday keys: {', '.join(missing_days)}."
        )

    return {
        day: normalize_period_list(payload[day], day)
        for day in TIMETABLE_DAYS
    }


def _extract_schedule_fields(doc: Dict[str, Any]) -> Dict[str, List[int]]:
    """Extract normalized integer period lists from a MongoDB timetable document."""
    schedule: Dict[str, List[int]] = {}
    for day in TIMETABLE_DAYS:
        raw_list = doc.get(day, [])
        if isinstance(raw_list, list):
            schedule[day] = sorted({
                int(p)
                for p in raw_list
                if not isinstance(p, bool)
                and isinstance(p, (int, float))
                and MIN_PERIOD <= int(p) <= MAX_PERIOD
            })
        else:
            schedule[day] = []
    return schedule


def get_user_timetable(
    user_id: int,
    client: Optional[MongoClient] = None,
) -> Optional[Dict[str, Any]]:
    """
    Retrieve an existing timetable document for user_id from MongoDB.
    Returns None if no timetable exists yet.
    """
    if user_id is None:
        return None

    coll = get_timetable_collection(client=client)
    doc = coll.find_one({"user_id": int(user_id)})
    if not doc:
        return None

    result = _extract_schedule_fields(doc)
    result["user_id"] = int(doc.get("user_id", user_id))
    result["name"] = str(doc.get("name") or "")
    return result


def user_has_timetable(
    user_id: int,
    client: Optional[MongoClient] = None,
) -> bool:
    """Return True if user_id already has a saved timetable document."""
    if user_id is None:
        return False
    coll = get_timetable_collection(client=client)
    return coll.find_one({"user_id": int(user_id)}, {"_id": 1}) is not None


def save_user_timetable(
    auth_user: Any,
    payload: Any,
    client: Optional[MongoClient] = None,
) -> Dict[str, Any]:
    """
    Insert a new timetable or update the existing timetable for the authenticated
    user without creating duplicate documents.

    MongoDB document schema:
        {
            "name": "<name>",
            "mon": [...],
            "tues": [...],
            "wed": [...],
            "thurs": [...],
            "fri": [...],
            "sat": [...],
            "user_id": <int>
        }
    """
    normalized = validate_and_normalize_timetable(payload)
    user_id, name = get_authenticated_user_record(auth_user, client=client)

    coll = get_timetable_collection(client=client)
    ensure_timetable_indexes(coll)

    document_fields: Dict[str, Any] = {
        "name": name,
        "mon": normalized["mon"],
        "tues": normalized["tues"],
        "wed": normalized["wed"],
        "thurs": normalized["thurs"],
        "fri": normalized["fri"],
        "sat": normalized["sat"],
        "user_id": int(user_id),
    }

    existing = coll.find_one({"user_id": int(user_id)}, {"_id": 1})
    if existing is not None:
        # Update existing document in place, preserving _id
        coll.update_one(
            {"_id": existing["_id"], "user_id": int(user_id)},
            {"$set": document_fields},
        )
        action = "updated"
    else:
        # Upsert keyed by user_id to prevent race-condition duplicates
        result = coll.update_one(
            {"user_id": int(user_id)},
            {"$set": document_fields},
            upsert=True,
        )
        action = "created" if result.upserted_id is not None else "updated"

    return {
        "action": action,
        "has_timetable": True,
        "timetable": normalized,
        "user_id": int(user_id),
        "name": name,
    }
