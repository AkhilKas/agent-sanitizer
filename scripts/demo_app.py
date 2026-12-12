"""Start the live demo in the browser (docs/DEMO.md).

python scripts/demo_app.py                 # live model on the local GPU + saved results
python scripts/demo_app.py --no-model      # saved results only, no GPU needed
"""

from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTERS = REPO / "active_adapters" / "Qwen3-4B-Instruct-2507-final-v7"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--adapters",
        type=Path,
        default=DEFAULT_ADAPTERS,
        help="folder with c4/adapter and c4t/adapter (release v7-adapters)",
    )
    parser.add_argument("--no-model", action="store_true", help="do not load the live model")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()

    import uvicorn

    from agent_sanitizer.demo.server import ModelState, create_app

    state = ModelState(None if args.no_model else args.adapters)
    state.start()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Demo running at {url} (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(state), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
