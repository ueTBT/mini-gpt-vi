"""Xuất lược đồ OpenAPI (kèm schema SSE chunk) trực tiếp từ FastAPI mà không khởi động server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving.api import create_app
from serving.engine import ServingConfig


def build_openapi_dict() -> dict[str, Any]:
    """Sinh từ điển OpenAPI thuần túy không nạp checkpoint mô hình."""
    cfg = ServingConfig(models=[])
    app_instance = create_app(engine=None, config=cfg, serve_static=False)
    return app_instance.openapi()


def main(argv: list[str] | None = None) -> int:
    """Xuất tệp JSON OpenAPI hoặc kiểm tra sai lệch (``--check``) phục vụ CI GĐ4.2."""
    parser = argparse.ArgumentParser(description="Xuất hoặc đối chiếu lược đồ OpenAPI của Mini-GPT.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "web" / "openapi.json",
        help="Đường dẫn ghi tệp OpenAPI JSON.",
    )
    parser.add_argument(
        "--check",
        type=Path,
        default=None,
        help="Nếu truyền, chỉ so sánh tệp hiện có với schema sinh từ Python (exit 1 nếu lệch).",
    )
    args = parser.parse_args(argv)

    rendered = json.dumps(build_openapi_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check is not None:
        if not args.check.is_file():
            print(f"[OpenAPI Check] Không tìm thấy tệp schema: {args.check}", file=sys.stderr)
            return 1
        existing = args.check.read_text(encoding="utf-8")
        if existing.replace("\r\n", "\n") != rendered:
            print(
                f"[OpenAPI Check] Phát hiện lệch schema giữa {args.check} và serving/schemas.py! "
                "Hãy chạy: python -m serving.export_openapi && npm --prefix web run gen:api",
                file=sys.stderr,
            )
            return 1
        print(f"[OpenAPI Check] Schema khớp 100% với {args.check}.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"[OpenAPI Export] Đã xuất lược đồ tại {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
