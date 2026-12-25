"""
Management command to download and verify required AI/ML model files from the
configured private Hugging Face repository (HF_MODEL_REPO / HF_TOKEN).
"""

from django.core.management.base import BaseCommand, CommandError

from accounts.services.model_provisioning import (
    MODEL_MANIFEST,
    ModelProvisioningError,
    ensure_models_available,
    get_models_status,
)


class Command(BaseCommand):
    help = "Provision and verify Svara-Vedha AI/ML model checkpoints from a private Hugging Face repo."

    def add_arguments(self, parser):
        parser.add_argument(
            "--groups",
            nargs="+",
            choices=sorted(MODEL_MANIFEST.keys()),
            help="Optional subset of model groups to provision (default: all).",
        )
        parser.add_argument(
            "--verify-only",
            action="store_true",
            help="Only verify local files and checksums without downloading.",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Force re-download from HF_MODEL_REPO even if local files pass checks.",
        )
        parser.add_argument(
            "--verify-checksums",
            action="store_true",
            help="Force full SHA-256 verification ignoring cached .verified.json markers.",
        )

    def handle(self, *args, **options):
        groups = options.get("groups")
        verify_only = bool(options.get("verify_only"))
        force_download = bool(options.get("force"))
        force_checksum = bool(options.get("verify_checksums"))

        if verify_only:
            report = get_models_status(groups=groups, force_checksum=force_checksum)
            for group_name, info in report["groups"].items():
                self.stdout.write(f"[{group_name}] {'OK' if info['ok'] else 'MISSING/INVALID'}")
                for item in info["files"]:
                    marker = "OK" if item["valid"] else "FAIL"
                    self.stdout.write(f"  - {marker}: {item['repo_path']} ({item['status']}) -> {item['local_path']}")
            if not report["ok"]:
                raise CommandError("One or more required model files are missing or failed verification.")
            self.stdout.write(self.style.SUCCESS("All requested model files are present and verified."))
            return

        try:
            summary = ensure_models_available(
                groups=groups,
                force_download=force_download,
                force_checksum=force_checksum,
                raise_on_missing_repo=True,
            )
        except ModelProvisioningError as exc:
            raise CommandError(str(exc)) from exc
        except Exception as exc:
            raise CommandError(f"Model provisioning failed: {exc}") from exc

        self.stdout.write(
            self.style.SUCCESS(
                f"Model provisioning complete: verified={summary['verified_count']}, "
                f"downloaded={len(summary['downloaded'])}, "
                f"revision={summary['revision'] or 'default'}."
            )
        )
