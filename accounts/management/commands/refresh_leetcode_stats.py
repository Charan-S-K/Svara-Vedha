"""
Django management command for periodic (12-hour) synchronization of cached
LeetCode statistics in MongoDB ('mentor.leetcode_stats').

Usage:
    python manage.py refresh_leetcode_stats
    python manage.py refresh_leetcode_stats --hours=12
"""

from django.core.management.base import BaseCommand

from accounts.services.mentee_service import refresh_due_leetcode_stats
from accounts.services.mongo_connection import MongoConnectionError


class Command(BaseCommand):
    help = "Refresh stale or missing LeetCode statistics in MongoDB mentor.leetcode_stats."

    def add_arguments(self, parser):
        parser.add_argument(
            "--hours",
            type=int,
            default=None,
            help="Refresh entries older than this many hours (defaults to LEETCODE_CACHE_TTL_HOURS).",
        )

    def handle(self, *args, **options):
        hours = options.get("hours")
        try:
            summary = refresh_due_leetcode_stats(hours=hours)
        except MongoConnectionError as exc:
            self.stderr.write(self.style.ERROR(f"MongoDB connection error: {exc}"))
            return

        self.stdout.write(
            self.style.SUCCESS(
                f"LeetCode sync finished: checked={summary['checked']}, "
                f"refreshed={summary['refreshed']}, "
                f"skipped_fresh={summary['skipped_fresh']}, "
                f"failed={summary['failed']}"
            )
        )
