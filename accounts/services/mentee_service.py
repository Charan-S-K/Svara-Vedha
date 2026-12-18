"""
Mentee Management Service for SVARA-BHAVA.

Integrates with:
- MongoDB 'mentor.mentees' for teacher-assigned student records
- MongoDB 'mentor.leetcode_stats' for cached public LeetCode statistics
- Existing 'user.users' collection for authenticated teacher verification
- Existing AttendanceRecord ORM and 'svaraabhava_biometrics.attendance_records'
"""

from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bson import ObjectId
from bson.errors import InvalidId
from django.conf import settings
from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection

from accounts.models import AttendanceRecord

from .mongo_connection import get_attendance_collection, get_mongo_client
from .user_sync import get_user_sync_collection

logger = logging.getLogger(__name__)

_DHYAN_MONGO_CLIENT: Optional[MongoClient] = None
_DHYAN_MONGO_URI: Optional[str] = None
_DHYAN_LAST_PING_TS: float = 0.0
_DHYAN_PING_TTL_SEC: float = 30.0
_MENTEE_INDEXES_ENSURED: set = set()

LEETCODE_GRAPHQL_URL = "https://leetcode.com/graphql"
LEETCODE_PROFILE_QUERY = """
query getUserProfile($username: String!) {
  matchedUser(username: $username) {
    username
    submitStats: submitStatsGlobal {
      acSubmissionNum {
        difficulty
        count
      }
    }
  }
}
"""
VALID_LEETCODE_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class MenteeServiceError(Exception):
    """Base exception for mentee service errors."""


class MenteeNotFoundError(MenteeServiceError):
    """Raised when a requested mentee record does not exist."""


class MenteeAuthorizationError(MenteeServiceError):
    """Raised when a teacher attempts to access or modify another mentor's mentee."""


class InvalidMenteeParameterError(ValueError):
    """Raised when query, filter, or identifier parameters fail validation."""


class TeacherRecordNotFoundError(MenteeServiceError):
    """Raised when the authenticated teacher's record is missing in MongoDB users."""


class InvalidTeacherUserIdError(MenteeServiceError):
    """Raised when the teacher's user_id in MongoDB users is missing or invalid."""


class LeetCodeFetchError(MenteeServiceError):
    """Raised when fetching public LeetCode statistics fails."""


class LeetCodeUserNotFoundError(LeetCodeFetchError):
    """Raised when the supplied LeetCode username does not exist on LeetCode."""


class ExternalMenteesFetchError(MenteeServiceError):
    """Raised when fetching mentees from the external DHYAN endpoint fails."""


def get_mentor_db_name() -> str:
    return (
        os.getenv("MENTOR_DATABASE")
        or getattr(settings, "MENTOR_DATABASE", None)
        or "mentor"
    )


def get_mentees_collection_name() -> str:
    return (
        os.getenv("MENTEES_COLLECTION")
        or getattr(settings, "MENTEES_COLLECTION", None)
        or "mentees"
    )


def get_leetcode_collection_name() -> str:
    return (
        os.getenv("LEETCODE_STATS_COLLECTION")
        or getattr(settings, "LEETCODE_STATS_COLLECTION", None)
        or "leetcode_stats"
    )


def get_attendance_shortage_threshold() -> float:
    raw = os.getenv("ATTENDANCE_SHORTAGE_THRESHOLD")
    if raw is not None and str(raw).strip():
        try:
            return float(raw)
        except ValueError:
            pass
    return float(getattr(settings, "ATTENDANCE_SHORTAGE_THRESHOLD", 75.0))


def get_leetcode_cache_ttl_hours() -> int:
    raw = os.getenv("LEETCODE_CACHE_TTL_HOURS")
    if raw is not None and str(raw).strip():
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return int(getattr(settings, "LEETCODE_CACHE_TTL_HOURS", 12))


def get_mentees_external_url() -> str:
    """Retrieve the external mentees endpoint URL from the DHYAN environment variable."""
    if "DHYAN" in os.environ:
        return str(os.environ.get("DHYAN") or "").strip()
    return str(getattr(settings, "DHYAN", "") or "").strip()


def get_mentees_collection(client: Optional[MongoClient] = None) -> Collection:
    if client is None:
        client = get_mongo_client()
    return client[get_mentor_db_name()][get_mentees_collection_name()]


def get_leetcode_stats_collection(client: Optional[MongoClient] = None) -> Collection:
    if client is None:
        client = get_mongo_client()
    return client[get_mentor_db_name()][get_leetcode_collection_name()]


def ensure_mentee_indexes(
    mentees_coll: Optional[Collection] = None,
    leetcode_coll: Optional[Collection] = None,
) -> None:
    """Create non-conflicting indexes for mentor.mentees and mentor.leetcode_stats."""
    try:
        if mentees_coll is not None:
            m_key = (id(mentees_coll.database.client), mentees_coll.full_name) if isinstance(mentees_coll, Collection) else None
            if m_key is None or m_key not in _MENTEE_INDEXES_ENSURED:
                existing = mentees_coll.index_information()
                keys_list = [info.get("key") for info in existing.values()]
                if [("mentor_id", 1)] not in keys_list and [("mentor_id", ASCENDING)] not in keys_list:
                    mentees_coll.create_index([("mentor_id", ASCENDING)], background=True)
                if [("usn", 1)] not in keys_list and [("usn", ASCENDING)] not in keys_list:
                    mentees_coll.create_index(
                        [("usn", ASCENDING)],
                        unique=True,
                        partialFilterExpression={"usn": {"$type": "string"}},
                        background=True,
                    )
                if m_key is not None:
                    _MENTEE_INDEXES_ENSURED.add(m_key)
        if leetcode_coll is not None:
            l_key = (id(leetcode_coll.database.client), leetcode_coll.full_name) if isinstance(leetcode_coll, Collection) else None
            if l_key is None or l_key not in _MENTEE_INDEXES_ENSURED:
                existing_lc = leetcode_coll.index_information()
                lc_keys = [info.get("key") for info in existing_lc.values()]
                if [("mentee_id", 1)] not in lc_keys and [("mentee_id", ASCENDING)] not in lc_keys:
                    leetcode_coll.create_index([("mentee_id", ASCENDING)], unique=True, background=True)
                if l_key is not None:
                    _MENTEE_INDEXES_ENSURED.add(l_key)
    except Exception as exc:
        logger.warning("Could not ensure mentor collection indexes: %s", exc)


def get_authenticated_teacher(
    auth_user: Any,
    client: Optional[MongoClient] = None,
) -> Tuple[int, str]:
    """
    Resolve the authenticated teacher's mentor_id and display name from the
    session user and existing 'user.users' collection.
    """
    if auth_user is None or not getattr(auth_user, "is_authenticated", False):
        raise PermissionError("Teacher authentication required.")

    teacher_id = int(auth_user.id)
    try:
        users_coll = get_user_sync_collection(client=client)
        user_doc = users_coll.find_one(
            {"userid": teacher_id},
            {"_id": 0, "userid": 1, "name": 1},
        )
        if user_doc and user_doc.get("userid") is not None:
            resolved_name = str(user_doc.get("name") or "").strip()
            if resolved_name:
                return int(user_doc["userid"]), resolved_name
    except Exception as exc:
        logger.warning("Unable to query user.users for teacher %s: %s", teacher_id, exc)

    fallback_name = (
        str(getattr(auth_user, "first_name", "") or "").strip()
        or str(getattr(auth_user, "username", "") or "").strip()
    )
    return teacher_id, fallback_name


def parse_mentee_object_id(mentee_id: str) -> ObjectId:
    """Validate and convert a string mentee identifier into a BSON ObjectId."""
    try:
        return ObjectId(str(mentee_id).strip())
    except (InvalidId, TypeError) as exc:
        raise InvalidMenteeParameterError("Invalid mentee identifier.") from exc


def is_mentor_owner(mentee_doc: Dict[str, Any], teacher_id: int) -> bool:
    """Verify the mentee document's mentor_id belongs to the authenticated teacher."""
    doc_mentor_id = mentee_doc.get("mentor_id")
    if doc_mentor_id is None:
        return False
    try:
        return int(doc_mentor_id) == int(teacher_id)
    except (TypeError, ValueError):
        return str(doc_mentor_id).strip() == str(teacher_id)


def _format_iso_timestamp(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict) and "$date" in value:
        return str(value["$date"])
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def _extract_mentee_id(doc: Dict[str, Any]) -> str:
    raw_id = doc.get("_id")
    if isinstance(raw_id, dict) and "$oid" in raw_id:
        return str(raw_id["$oid"]).strip()
    if raw_id is not None and str(raw_id).strip():
        return str(raw_id).strip()
    alt_id = doc.get("id")
    if alt_id is not None and str(alt_id).strip():
        return str(alt_id).strip()
    return ""


def _extract_mentees_from_payload(payload: Any) -> List[Dict[str, Any]]:
    """
    Extract mentee documents from the external DHYAN endpoint payload.
    Only reads mentee records and never falls back to the 'users' collection.
    """
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        raise ExternalMenteesFetchError(
            "Unexpected response format from the configured DHYAN mentees endpoint."
        )

    if payload.get("success") is False:
        raise ExternalMenteesFetchError(
            str(
                payload.get("error")
                or payload.get("message")
                or "External mentees endpoint returned an error."
            )
        )

    if isinstance(payload.get("mentees"), list):
        return [item for item in payload["mentees"] if isinstance(item, dict)]

    mentor_section = payload.get("mentor")
    if isinstance(mentor_section, dict) and isinstance(mentor_section.get("mentees"), list):
        return [item for item in mentor_section["mentees"] if isinstance(item, dict)]

    data_section = payload.get("data")
    if isinstance(data_section, list):
        return [item for item in data_section if isinstance(item, dict)]
    if isinstance(data_section, dict):
        if isinstance(data_section.get("mentees"), list):
            return [item for item in data_section["mentees"] if isinstance(item, dict)]
        nested_mentor = data_section.get("mentor")
        if isinstance(nested_mentor, dict) and isinstance(nested_mentor.get("mentees"), list):
            return [item for item in nested_mentor["mentees"] if isinstance(item, dict)]

    for key in ("results", "records", "documents", "items"):
        if isinstance(payload.get(key), list):
            return [item for item in payload[key] if isinstance(item, dict)]

    raise ExternalMenteesFetchError(
        "DHYAN endpoint response did not contain a recognizable mentees list."
    )


def _get_dhyan_mongo_client(uri: str, timeout_ms: int = 8000) -> MongoClient:
    """
    Get or initialize a dedicated PyMongo client for the DHYAN MongoDB URI
    without modifying the application's primary MONGODB_URI connection.
    """
    global _DHYAN_MONGO_CLIENT, _DHYAN_MONGO_URI, _DHYAN_LAST_PING_TS

    if _DHYAN_MONGO_CLIENT is not None and _DHYAN_MONGO_URI == uri:
        now = time.monotonic()
        if (now - _DHYAN_LAST_PING_TS) < _DHYAN_PING_TTL_SEC:
            return _DHYAN_MONGO_CLIENT
        try:
            _DHYAN_MONGO_CLIENT.admin.command("ping")
            _DHYAN_LAST_PING_TS = now
            return _DHYAN_MONGO_CLIENT
        except Exception:
            try:
                _DHYAN_MONGO_CLIENT.close()
            except Exception:
                pass
            _DHYAN_MONGO_CLIENT = None
            _DHYAN_MONGO_URI = None
            _DHYAN_LAST_PING_TS = 0.0

    client_kwargs: Dict[str, Any] = {
        "serverSelectionTimeoutMS": timeout_ms,
        "connectTimeoutMS": timeout_ms,
        "socketTimeoutMS": max(timeout_ms, 8000),
        "maxPoolSize": 20,
        "minPoolSize": 0,
        "retryWrites": True,
        "appname": "SvaraabhavaDhyanMentees",
    }
    try:
        import certifi
        ca_path = certifi.where()
        if os.path.exists(ca_path):
            client_kwargs["tlsCAFile"] = ca_path
    except ImportError:
        pass

    try:
        client = MongoClient(uri, **client_kwargs)
        client.admin.command("ping")
        _DHYAN_MONGO_CLIENT = client
        _DHYAN_MONGO_URI = uri
        _DHYAN_LAST_PING_TS = time.monotonic()
        return _DHYAN_MONGO_CLIENT
    except Exception as exc:
        if "client" in locals():
            try:
                client.close()
            except Exception:
                pass
        raise ExternalMenteesFetchError(
            f"Unable to connect to DHYAN MongoDB data source: {exc}"
        ) from exc


def fetch_external_mentees(timeout: float = 10.0) -> List[Dict[str, Any]]:
    """
    Fetch mentee records from the source configured in the DHYAN environment
    variable (supports MongoDB connection URIs targeting mentor.mentees as well
    as HTTP/HTTPS JSON endpoints). Never reads from the 'users' collection.
    """
    url = get_mentees_external_url()
    if not url:
        raise ExternalMenteesFetchError(
            "DHYAN environment variable is not configured. Please set DHYAN in .env."
        )

    lower_url = url.lower()
    if lower_url.startswith("mongodb://") or lower_url.startswith("mongodb+srv://"):
        try:
            dhyan_client = _get_dhyan_mongo_client(url, timeout_ms=int(timeout * 1000))
            mentees_coll = dhyan_client[get_mentor_db_name()][get_mentees_collection_name()]
            return list(mentees_coll.find({}))
        except ExternalMenteesFetchError:
            raise
        except Exception as exc:
            raise ExternalMenteesFetchError(
                f"Failed to query mentor.mentees via DHYAN: {exc}"
            ) from exc

    req = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "SVARAABHAVA-MenteeTracker/1.0",
        },
        method="GET",
    )

    try:
        with urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise ExternalMenteesFetchError(
                    f"External mentees endpoint returned HTTP {resp.status}."
                )
            raw_body = resp.read().decode("utf-8")
            payload = json.loads(raw_body)
    except ExternalMenteesFetchError:
        raise
    except HTTPError as exc:
        raise ExternalMenteesFetchError(
            f"External mentees endpoint HTTP error: {exc.code}."
        ) from exc
    except URLError as exc:
        raise ExternalMenteesFetchError(
            f"Unable to reach external mentees endpoint: {exc.reason}."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ExternalMenteesFetchError(
            "External mentees endpoint returned invalid JSON."
        ) from exc
    except Exception as exc:
        raise ExternalMenteesFetchError(
            f"Failed to retrieve mentees from external endpoint: {exc}"
        ) from exc

    return _extract_mentees_from_payload(payload)


def _parse_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def normalize_backlogs_info(raw_value: Any) -> Tuple[Optional[int], Optional[bool], str]:
    """
    Normalize backlog information without assuming an arbitrary format.
    Returns (count_or_none, has_backlogs_or_none, display_label).
    """
    if raw_value is None or raw_value == "":
        return None, None, "N/A"
    if isinstance(raw_value, bool):
        return (1 if raw_value else 0), raw_value, ("Has Backlogs" if raw_value else "No Backlogs")
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        count = max(0, int(raw_value))
        return count, (count > 0), (f"{count} Backlog{'s' if count != 1 else ''}" if count > 0 else "None (0)")
    if isinstance(raw_value, list):
        count = len(raw_value)
        return count, (count > 0), (f"{count} Backlog{'s' if count != 1 else ''}" if count > 0 else "None (0)")
    text = str(raw_value).strip()
    lower = text.lower()
    if lower in ("none", "no", "false", "nil", "clear"):
        return 0, False, "None (0)"
    if lower in ("yes", "true"):
        return 1, True, "Has Backlogs"
    try:
        count = max(0, int(float(text)))
        return count, (count > 0), (f"{count} Backlog{'s' if count != 1 else ''}" if count > 0 else "None (0)")
    except ValueError:
        return None, True, text


def _build_attendance_lookup(
    mentee_docs: List[Dict[str, Any]],
    client: Optional[MongoClient] = None,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Batch-query existing MongoDB 'attendance_records' and Django AttendanceRecord ORM
    without issuing N+1 queries.
    Returns (mongo_counts_by_key, orm_counts_by_user_id_or_email).
    """
    mongo_counts: Dict[str, int] = {}
    orm_counts: Dict[str, int] = {}

    user_id_set: set = set()
    int_user_id_set: set = set()
    email_set: set = set()
    usn_set: set = set()

    for doc in mentee_docs:
        uid = doc.get("user_id") or doc.get("student_id")
        if uid is not None and str(uid).strip():
            uid_s = str(uid).strip()
            user_id_set.add(uid_s)
            try:
                int_user_id_set.add(int(uid))
            except (TypeError, ValueError):
                pass
        usn = str(doc.get("usn") or "").strip()
        if usn:
            usn_set.add(usn)
        email = str(doc.get("email") or "").strip()
        if email:
            email_set.add(email.lower())

    user_ids = list(user_id_set)
    int_user_ids = list(int_user_id_set)
    emails = list(email_set)
    usns = list(usn_set)

    # 1. MongoDB attendance_records (existing collection)
    if user_ids or usns:
        try:
            att_coll = get_attendance_collection() if client is None else client[
                os.getenv("MONGODB_DATABASE") or getattr(settings, "MONGODB_DATABASE", "svaraabhava_biometrics")
            ][
                os.getenv("MONGODB_ATTENDANCE_COLLECTION") or getattr(settings, "MONGODB_ATTENDANCE_COLLECTION", "attendance_records")
            ]
            or_clauses = []
            if user_ids:
                or_clauses.append({"user_id": {"$in": user_ids}})
            if usns:
                or_clauses.append({"usn": {"$in": usns}})
            if or_clauses:
                for rec in att_coll.find({"$or": or_clauses}, {"user_id": 1, "usn": 1, "status": 1}):
                    status = str(rec.get("status") or "PRESENT").upper()
                    if status in ("PRESENT", "LATE", "RECORDED"):
                        if rec.get("user_id") is not None:
                            k = f"uid:{str(rec['user_id']).strip()}"
                            mongo_counts[k] = mongo_counts.get(k, 0) + 1
                        if rec.get("usn"):
                            k = f"usn:{str(rec['usn']).strip().upper()}"
                            mongo_counts[k] = mongo_counts.get(k, 0) + 1
        except Exception as exc:
            logger.warning("Could not read MongoDB attendance_records: %s", exc)

    # 2. Django AttendanceRecord ORM (existing model)
    if int_user_ids or emails:
        try:
            if int_user_ids:
                for uid_val, status_val in AttendanceRecord.objects.filter(user_id__in=int_user_ids).values_list("user_id", "status"):
                    if str(status_val or "").upper() == "PRESENT":
                        k = f"uid:{uid_val}"
                        orm_counts[k] = orm_counts.get(k, 0) + 1
            if emails:
                for email_val, status_val in AttendanceRecord.objects.filter(user__email__in=emails).values_list("user__email", "status"):
                    if str(status_val or "").upper() == "PRESENT":
                        k = f"email:{str(email_val).lower()}"
                        orm_counts[k] = orm_counts.get(k, 0) + 1
        except Exception as exc:
            logger.warning("Could not read Django AttendanceRecord table: %s", exc)

    return mongo_counts, orm_counts


def resolve_mentee_attendance(
    mentee_doc: Dict[str, Any],
    mongo_counts: Optional[Dict[str, int]] = None,
    orm_counts: Optional[Dict[str, int]] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Resolve attendance percentage/status from existing attendance sources without
    fabricating missing figures.
    """
    if threshold is None:
        threshold = get_attendance_shortage_threshold()

    # Check if an attendance percentage is directly provided on the mentee record
    raw_pct = mentee_doc.get("attendance_percentage")
    if raw_pct is None and isinstance(mentee_doc.get("attendance"), dict):
        raw_pct = mentee_doc["attendance"].get("percentage")
    elif raw_pct is None and isinstance(mentee_doc.get("attendance"), (int, float)):
        raw_pct = mentee_doc.get("attendance")

    if raw_pct is not None and not isinstance(raw_pct, bool):
        try:
            pct = round(float(raw_pct), 1)
            pct = max(0.0, min(100.0, pct))
            is_shortage = pct < threshold
            return {
                "percentage": pct,
                "display": f"{pct:.1f}%" if pct % 1 != 0 else f"{int(pct)}%",
                "status": "Shortage" if is_shortage else "Sufficient",
                "is_shortage": is_shortage,
                "threshold": threshold,
                "present_days": mentee_doc.get("attended_classes"),
                "source": "mentee_attendance_summary",
            }
        except (TypeError, ValueError):
            pass

    # Check attended / total counts if present in record
    attended = mentee_doc.get("attended_classes")
    total = mentee_doc.get("total_classes")
    if attended is not None and total is not None:
        try:
            attended_n = float(attended)
            total_n = float(total)
            if total_n > 0:
                pct = round((attended_n / total_n) * 100.0, 1)
                pct = max(0.0, min(100.0, pct))
                is_shortage = pct < threshold
                return {
                    "percentage": pct,
                    "display": f"{pct:.1f}%" if pct % 1 != 0 else f"{int(pct)}%",
                    "status": "Shortage" if is_shortage else "Sufficient",
                    "is_shortage": is_shortage,
                    "threshold": threshold,
                    "present_days": int(attended_n),
                    "source": "class_counts",
                }
        except (TypeError, ValueError):
            pass

    # Fall back to existing biometric punch records (attendance_records / AttendanceRecord)
    mongo_counts = mongo_counts or {}
    orm_counts = orm_counts or {}
    uid = mentee_doc.get("user_id") or mentee_doc.get("student_id")
    usn = str(mentee_doc.get("usn") or "").strip().upper()
    email = str(mentee_doc.get("email") or "").strip().lower()

    punch_count = 0
    if uid is not None:
        punch_count = max(
            mongo_counts.get(f"uid:{str(uid).strip()}", 0),
            orm_counts.get(f"uid:{str(uid).strip()}", 0),
        )
    if punch_count == 0 and usn:
        punch_count = mongo_counts.get(f"usn:{usn}", 0)
    if punch_count == 0 and email:
        punch_count = orm_counts.get(f"email:{email}", 0)

    if punch_count > 0:
        return {
            "percentage": None,
            "display": f"{punch_count} Day{'s' if punch_count != 1 else ''} Recorded",
            "status": "Recorded",
            "is_shortage": None,
            "threshold": threshold,
            "present_days": punch_count,
            "source": "attendance_records",
        }

    return {
        "percentage": None,
        "display": "No Data",
        "status": "Not Available",
        "is_shortage": None,
        "threshold": threshold,
        "present_days": 0,
        "source": None,
    }


def _get_cached_leetcode_map(
    mentee_ids: Iterable[ObjectId],
    client: Optional[MongoClient] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load cached LeetCode statistics from mentor.leetcode_stats in a single query."""
    id_list = list(mentee_ids)
    if not id_list:
        return {}

    try:
        coll = get_leetcode_stats_collection(client=client)
        str_ids = [str(mid) for mid in id_list]
        docs = coll.find({"mentee_id": {"$in": id_list + str_ids}})
    except Exception as exc:
        logger.warning("Could not read cached LeetCode stats from MongoDB: %s", exc)
        return {}

    stats_map: Dict[str, Dict[str, Any]] = {}
    for doc in docs:
        key = str(doc.get("mentee_id"))
        stats_map[key] = {
            "leetcode_username": str(doc.get("leetcode_username") or ""),
            "total_solved": doc.get("total_solved"),
            "easy": doc.get("easy"),
            "medium": doc.get("medium"),
            "hard": doc.get("hard"),
            "last_synced": _format_iso_timestamp(doc.get("last_synced")),
        }
    return stats_map


def fetch_leetcode_public_stats(username: str, timeout: float = 6.0) -> Dict[str, Any]:
    """
    Query LeetCode's public GraphQL endpoint for solved question counts without
    requesting or storing any credentials or session cookies.
    """
    clean_username = str(username or "").strip()
    if not clean_username or not VALID_LEETCODE_USERNAME_RE.match(clean_username):
        raise LeetCodeUserNotFoundError("Invalid or empty LeetCode username.")

    body = json.dumps({
        "query": LEETCODE_PROFILE_QUERY,
        "variables": {"username": clean_username},
    }).encode("utf-8")

    req = Request(
        LEETCODE_GRAPHQL_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "SVARAABHAVA-MenteeTracker/1.0",
            "Referer": "https://leetcode.com/",
        },
        method="POST",
    )

    try:
        with urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise LeetCodeFetchError(f"LeetCode endpoint returned HTTP {resp.status}.")
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        raise LeetCodeFetchError(f"LeetCode HTTP error: {exc.code}") from exc
    except URLError as exc:
        raise LeetCodeFetchError(f"LeetCode network error: {exc.reason}") from exc
    except Exception as exc:
        raise LeetCodeFetchError(f"Failed to parse LeetCode response: {exc}") from exc

    matched = (payload.get("data") or {}).get("matchedUser")
    if not matched:
        raise LeetCodeUserNotFoundError(
            f"LeetCode user '{clean_username}' was not found."
        )

    submissions = (matched.get("submitStats") or {}).get("acSubmissionNum") or []
    counts = {"All": None, "Easy": 0, "Medium": 0, "Hard": 0}
    for item in submissions:
        diff = item.get("difficulty")
        if diff in counts and item.get("count") is not None:
            counts[diff] = int(item["count"])

    if counts["All"] is None:
        counts["All"] = int(counts["Easy"] or 0) + int(counts["Medium"] or 0) + int(counts["Hard"] or 0)

    return {
        "leetcode_username": str(matched.get("username") or clean_username),
        "total_solved": int(counts["All"]),
        "easy": int(counts["Easy"] or 0),
        "medium": int(counts["Medium"] or 0),
        "hard": int(counts["Hard"] or 0),
    }


def upsert_leetcode_stats(
    mentee_id: ObjectId,
    stats: Dict[str, Any],
    client: Optional[MongoClient] = None,
) -> Dict[str, Any]:
    """
    Insert or update a mentee's cached statistics in mentor.leetcode_stats without
    creating duplicate documents.
    """
    coll = get_leetcode_stats_collection(client=client)
    ensure_mentee_indexes(leetcode_coll=coll)

    now_utc = datetime.now(timezone.utc)
    fields = {
        "mentee_id": mentee_id,
        "leetcode_username": str(stats["leetcode_username"]),
        "total_solved": int(stats["total_solved"]),
        "easy": int(stats["easy"]),
        "medium": int(stats["medium"]),
        "hard": int(stats["hard"]),
        "last_synced": now_utc,
    }

    coll.update_one(
        {"mentee_id": mentee_id},
        {"$set": fields},
        upsert=True,
    )

    return {
        "leetcode_username": fields["leetcode_username"],
        "total_solved": fields["total_solved"],
        "easy": fields["easy"],
        "medium": fields["medium"],
        "hard": fields["hard"],
        "last_synced": now_utc.isoformat(),
    }


def refresh_mentee_leetcode_stats(
    auth_user: Any,
    mentee_id: str,
    client: Optional[MongoClient] = None,
) -> Dict[str, Any]:
    """
    Isolated manual refresh for a single mentee's LeetCode statistics.
    Verifies mentor ownership and leaves existing valid cache intact on failure.
    """
    teacher_id, _ = get_authenticated_teacher(auth_user, client=client)
    obj_id = parse_mentee_object_id(mentee_id)

    mentees_coll = get_mentees_collection(client=client)
    doc = mentees_coll.find_one({"_id": obj_id})
    if not doc:
        raise MenteeNotFoundError("Mentee record not found.")
    if not is_mentor_owner(doc, teacher_id):
        raise MenteeAuthorizationError("You are not authorized to refresh this mentee's statistics.")

    username = str(doc.get("leetcode_username") or "").strip()
    if not username:
        raise LeetCodeUserNotFoundError("No LeetCode username is registered for this mentee.")

    stats = fetch_leetcode_public_stats(username)
    return upsert_leetcode_stats(obj_id, stats, client=client)


def refresh_due_leetcode_stats(
    hours: Optional[int] = None,
    client: Optional[MongoClient] = None,
) -> Dict[str, int]:
    """
    Periodic 12-hour synchronization job for mentees with registered LeetCode
    usernames whose cache is missing or older than `hours`.
    Never replaces valid cached stats on failure.
    """
    ttl_hours = hours if hours is not None else get_leetcode_cache_ttl_hours()
    cutoff = datetime.now(timezone.utc) - timedelta(hours=ttl_hours)

    mentees_coll = get_mentees_collection(client=client)
    stats_coll = get_leetcode_stats_collection(client=client)
    ensure_mentee_indexes(mentees_coll=mentees_coll, leetcode_coll=stats_coll)

    mentees = list(mentees_coll.find(
        {"leetcode_username": {"$exists": True, "$ne": ""}},
        {"_id": 1, "leetcode_username": 1},
    ))
    existing_map = {
        str(d.get("mentee_id")): d
        for d in stats_coll.find({}, {"mentee_id": 1, "last_synced": 1, "leetcode_username": 1})
    }

    summary = {"checked": 0, "refreshed": 0, "skipped_fresh": 0, "failed": 0}
    for m in mentees:
        summary["checked"] += 1
        mid = m["_id"]
        username = str(m.get("leetcode_username") or "").strip()
        if not username:
            continue
        cached = existing_map.get(str(mid))
        if cached and cached.get("leetcode_username") == username:
            last_dt = _parse_datetime(cached.get("last_synced"))
            if last_dt and last_dt >= cutoff:
                summary["skipped_fresh"] += 1
                continue

        try:
            fresh = fetch_leetcode_public_stats(username)
            upsert_leetcode_stats(mid, fresh, client=client)
            summary["refreshed"] += 1
        except Exception as exc:
            summary["failed"] += 1
            logger.warning(
                "Periodic LeetCode sync failed for mentee %s (%s): %s",
                mid, username, exc,
            )

    return summary


def _serialize_mentee(
    doc: Dict[str, Any],
    leetcode_map: Dict[str, Dict[str, Any]],
    mongo_att_counts: Dict[str, int],
    orm_att_counts: Dict[str, int],
    threshold: float,
) -> Dict[str, Any]:
    mentee_oid = _extract_mentee_id(doc)
    leetcode_username = str(doc.get("leetcode_username") or "").strip()
    cached_lc = leetcode_map.get(mentee_oid)
    doc_lc = doc.get("leetcode_stats") if isinstance(doc.get("leetcode_stats"), dict) else None
    cached_total = cached_lc.get("total_solved") if cached_lc else None
    doc_total = None
    if doc_lc is not None:
        doc_total = doc_lc.get("total_solved") if doc_lc.get("total_solved") is not None else doc_lc.get("total")
    resolved_lc = cached_lc if (cached_lc and cached_total is not None) else doc_lc
    resolved_total = cached_total if (cached_lc and cached_total is not None) else doc_total

    if not leetcode_username:
        lc_info = {
            "status": "missing_username",
            "leetcode_username": "",
            "total_solved": None,
            "easy": None,
            "medium": None,
            "hard": None,
            "last_synced": None,
            "display": "Not Linked",
        }
    elif resolved_lc and resolved_total is not None:
        total_solved = int(resolved_total)
        lc_info = {
            "status": "cached",
            "leetcode_username": resolved_lc.get("leetcode_username") or leetcode_username,
            "total_solved": total_solved,
            "easy": resolved_lc.get("easy"),
            "medium": resolved_lc.get("medium"),
            "hard": resolved_lc.get("hard"),
            "last_synced": _format_iso_timestamp(resolved_lc.get("last_synced")),
            "display": str(total_solved),
        }
    else:
        lc_info = {
            "status": "unavailable",
            "leetcode_username": leetcode_username,
            "total_solved": None,
            "easy": None,
            "medium": None,
            "hard": None,
            "last_synced": None,
            "display": "Pending Sync",
        }

    backlog_count, has_backlogs, backlog_display = normalize_backlogs_info(doc.get("backlogs"))
    attendance_info = resolve_mentee_attendance(
        doc,
        mongo_counts=mongo_att_counts,
        orm_counts=orm_att_counts,
        threshold=threshold,
    )

    raw_year = doc.get("current_year")
    year_str = str(raw_year).strip() if raw_year is not None and str(raw_year).strip() else ""

    return {
        "id": mentee_oid,
        "name": str(doc.get("full_name") or doc.get("name") or "").strip(),
        "usn": str(doc.get("usn") or "").strip(),
        "email": str(doc.get("email") or "").strip(),
        "phone": str(doc.get("phone") or "").strip(),
        "photo": str(doc.get("profile_photo") or doc.get("photo") or "").strip(),
        "address": str(doc.get("address") or "").strip(),
        "current_year": raw_year if raw_year not in (None, "") else None,
        "current_year_str": year_str,
        "backlogs": backlog_count,
        "has_backlogs": has_backlogs,
        "backlog_display": backlog_display,
        "leetcode_username": leetcode_username,
        "leetcode_stats": lc_info,
        "attendance": attendance_info,
        "created_at": _format_iso_timestamp(doc.get("created_at")),
    }


def _validate_list_params(
    sort_order: str,
    backlog_filter: str,
    attendance_filter: str,
) -> Tuple[str, str, str]:
    clean_sort = str(sort_order or "asc").strip().lower()
    if clean_sort not in ("asc", "desc"):
        raise InvalidMenteeParameterError("Sort order must be 'asc' or 'desc'.")

    clean_backlog = str(backlog_filter or "").strip().lower()
    if clean_backlog not in ("", "all", "with_backlogs", "no_backlogs"):
        raise InvalidMenteeParameterError("Invalid backlog filter value.")
    if clean_backlog == "all":
        clean_backlog = ""

    clean_attendance = str(attendance_filter or "").strip().lower()
    if clean_attendance not in ("", "all", "shortage", "sufficient"):
        raise InvalidMenteeParameterError("Invalid attendance filter value.")
    if clean_attendance == "all":
        clean_attendance = ""

    return clean_sort, clean_backlog, clean_attendance


def list_teacher_mentees(
    auth_user: Any,
    query: str = "",
    sort_order: str = "asc",
    year: str = "",
    backlog_filter: str = "",
    attendance_filter: str = "",
    client: Optional[MongoClient] = None,
) -> Dict[str, Any]:
    """
    Fetch mentees assigned strictly to the authenticated teacher, enrich them
    with cached LeetCode statistics and existing attendance data, and apply
    validated search, combined filters, and in-memory sorting.
    """
    teacher_id, teacher_name = get_authenticated_teacher(auth_user, client=client)
    clean_sort, clean_backlog, clean_attendance = _validate_list_params(
        sort_order, backlog_filter, attendance_filter
    )
    clean_query = str(query or "").strip().lower()
    clean_year = str(year or "").strip()
    if clean_year.lower() == "all":
        clean_year = ""

    raw_docs = fetch_external_mentees()

    threshold = get_attendance_shortage_threshold()
    object_ids: List[ObjectId] = []
    for d in raw_docs:
        oid_str = _extract_mentee_id(d)
        try:
            object_ids.append(ObjectId(oid_str))
        except (InvalidId, TypeError):
            pass

    leetcode_map = _get_cached_leetcode_map(object_ids, client=client) if object_ids else {}
    mongo_att, orm_att = _build_attendance_lookup(raw_docs, client=client)

    all_mentees = [
        _serialize_mentee(d, leetcode_map, mongo_att, orm_att, threshold)
        for d in raw_docs
    ]

    # Collect distinct academic years present across the teacher's mentees
    available_years = sorted(
        {m["current_year_str"] for m in all_mentees if m["current_year_str"]},
        key=lambda val: (0, int(val)) if val.isdigit() else (1, val),
    )

    filtered: List[Dict[str, Any]] = []
    for item in all_mentees:
        if clean_query:
            name_match = clean_query in item["name"].lower()
            usn_match = clean_query in item["usn"].lower()
            if not (name_match or usn_match):
                continue

        if clean_year and item["current_year_str"] != clean_year:
            continue

        if clean_backlog == "with_backlogs" and item["has_backlogs"] is not True:
            continue
        if clean_backlog == "no_backlogs" and item["has_backlogs"] is not False:
            continue

        if clean_attendance == "shortage" and item["attendance"]["is_shortage"] is not True:
            continue
        if clean_attendance == "sufficient" and item["attendance"]["is_shortage"] is not False:
            continue

        filtered.append(item)

    # In-memory sort by mentee name (never alters MongoDB documents)
    filtered.sort(
        key=lambda m: (m["name"].lower(), m["usn"].lower()),
        reverse=(clean_sort == "desc"),
    )

    return {
        "teacher_id": teacher_id,
        "teacher_name": teacher_name,
        "total_assigned": len(all_mentees),
        "filtered_count": len(filtered),
        "available_years": available_years,
        "attendance_threshold": threshold,
        "mentees": filtered,
    }


def get_teacher_mentee_detail(
    auth_user: Any,
    mentee_id: str,
    client: Optional[MongoClient] = None,
) -> Dict[str, Any]:
    """Retrieve full details for a single mentee after verifying mentor ownership."""
    teacher_id, _ = get_authenticated_teacher(auth_user, client=client)
    obj_id = parse_mentee_object_id(mentee_id)

    mentees_coll = get_mentees_collection(client=client)
    doc = mentees_coll.find_one({"_id": obj_id})
    if not doc:
        raise MenteeNotFoundError("Mentee record not found.")
    if not is_mentor_owner(doc, teacher_id):
        raise MenteeAuthorizationError("You are not authorized to view this mentee's details.")

    threshold = get_attendance_shortage_threshold()
    leetcode_map = _get_cached_leetcode_map([obj_id], client=client)
    mongo_att, orm_att = _build_attendance_lookup([doc], client=client)
    return _serialize_mentee(doc, leetcode_map, mongo_att, orm_att, threshold)


def delete_teacher_mentee(
    auth_user: Any,
    mentee_id: str,
    client: Optional[MongoClient] = None,
) -> Dict[str, str]:
    """
    Delete only the mentee assignment document from mentor.mentees after
    verifying mentor ownership. Does NOT delete any student user account or
    unrelated records.
    """
    teacher_id, _ = get_authenticated_teacher(auth_user, client=client)
    obj_id = parse_mentee_object_id(mentee_id)

    mentees_coll = get_mentees_collection(client=client)
    doc = mentees_coll.find_one({"_id": obj_id})
    if not doc:
        raise MenteeNotFoundError("Mentee record not found.")
    if not is_mentor_owner(doc, teacher_id):
        raise MenteeAuthorizationError("You are not authorized to delete this mentee.")

    result = mentees_coll.delete_one({
        "_id": obj_id,
        "mentor_id": {"$in": [int(teacher_id), str(teacher_id)]},
    })
    if result.deleted_count != 1:
        raise MenteeNotFoundError("Mentee record could not be deleted or was already removed.")

    return {
        "id": str(obj_id),
        "name": str(doc.get("name") or ""),
        "usn": str(doc.get("usn") or ""),
    }


def get_teacher_qr_user_id(
    auth_user: Any,
    client: Optional[MongoClient] = None,
) -> str:
    """
    Strictly retrieve the currently authenticated teacher's user_id from the
    existing MongoDB users collection ('user.users'). Never falls back to hardcoded
    values or client-supplied parameters.
    """
    if auth_user is None or not getattr(auth_user, "is_authenticated", False):
        raise PermissionError("Teacher authentication required.")

    raw_auth_id = getattr(auth_user, "id", None)
    if raw_auth_id is None:
        raise TeacherRecordNotFoundError("Authenticated teacher identity is unavailable.")

    users_coll = get_user_sync_collection(client=client)

    candidate_ids: List[Any] = []
    try:
        candidate_ids.append(int(raw_auth_id))
    except (TypeError, ValueError):
        pass
    candidate_ids.append(str(raw_auth_id).strip())

    user_doc = users_coll.find_one(
        {
            "$or": [
                {"user_id": {"$in": candidate_ids}},
                {"userid": {"$in": candidate_ids}},
            ]
        },
        {"_id": 0, "user_id": 1, "userid": 1, "name": 1, "email": 1},
    )

    if user_doc is None:
        email = str(getattr(auth_user, "email", "") or "").strip()
        if email:
            user_doc = users_coll.find_one(
                {"email": {"$regex": f"^{re.escape(email)}$", "$options": "i"}},
                {"_id": 0, "user_id": 1, "userid": 1, "name": 1, "email": 1},
            )

    if user_doc is None:
        raise TeacherRecordNotFoundError(
            "Authenticated teacher record was not found in the MongoDB users collection."
        )

    resolved_uid = user_doc.get("user_id")
    if resolved_uid is None:
        resolved_uid = user_doc.get("userid")

    if resolved_uid is None or isinstance(resolved_uid, bool):
        raise InvalidTeacherUserIdError(
            "Teacher user_id is missing or invalid in the MongoDB users collection."
        )

    uid_str = str(resolved_uid).strip()
    if not uid_str:
        raise InvalidTeacherUserIdError(
            "Teacher user_id is empty in the MongoDB users collection."
        )

    return uid_str


def generate_teacher_qr_png(user_id_str: str) -> bytes:
    """
    Generate a high-resolution standard QR code PNG encoding only the teacher's
    authenticated user_id string with a clean white background and quiet zone.
    """
    clean_payload = str(user_id_str or "").strip()
    if not clean_payload:
        raise InvalidTeacherUserIdError("Cannot generate QR code for an empty user_id.")

    import segno

    qr = segno.make(clean_payload, error="M", micro=False)
    buffer = io.BytesIO()
    qr.save(
        buffer,
        kind="png",
        scale=14,
        border=4,
        dark="#000000",
        light="#ffffff",
    )
    return buffer.getvalue()
