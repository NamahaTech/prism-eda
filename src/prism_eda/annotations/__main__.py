"""Run ``python -m prism_eda.annotations PROJECT [--create]``."""

from __future__ import annotations

import argparse
import threading

from .project import AnnotationProject


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local image and robot-video annotation"
    )
    parser.add_argument("project")
    parser.add_argument("--create", action="store_true")
    parser.add_argument(
        "--demo", action="store_true", help="Create a synthetic demo (needs FFmpeg)"
    )
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.demo:
        from .demo import create_demo

        project = create_demo(args.project)
    else:
        project = (
            AnnotationProject.create(args.project)
            if args.create
            else AnnotationProject.open(args.project)
        )
    with project.serve(port=args.port, open_browser=not args.no_browser) as editor:
        print(f"Local annotation editor: {editor.url}", flush=True)
        print("Press Ctrl+C to stop. Completed edits are saved automatically.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
