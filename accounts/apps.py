import os
import sys
import threading
from django.apps import AppConfig


class AccountConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "accounts"

    def ready(self):
        # Do not run warmup during migrations, management commands, or outer runserver reloader
        if os.environ.get("ENABLE_FACE_WARMUP", "true").lower() not in ("true", "1", "yes"):
            return
        cmd_args = sys.argv[1:] if len(sys.argv) > 1 else []
        skip_cmds = {
            "migrate", "makemigrations", "collectstatic", "check", "test",
            "showmigrations", "sync_users_to_mongo", "refresh_leetcode_stats",
            "download_models", "shell", "dbshell", "createsuperuser",
            "dumpdata", "loaddata",
        }
        if any(cmd in skip_cmds for cmd in cmd_args):
            return
        if "runserver" in cmd_args and "--noreload" not in cmd_args and os.environ.get("RUN_MAIN") != "true":
            return

        def _warmup_worker():
            try:
                from .services.face_recognition import FaceRecognitionService
                service = FaceRecognitionService.get_instance()
                import numpy as np
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                service.app.get(dummy)
            except Exception:
                pass

        warmup_thread = threading.Thread(target=_warmup_worker, daemon=True, name="InsightFaceWarmupThread")
        warmup_thread.start()
