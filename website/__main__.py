"""Open the site on this computer.

``python -m website`` reloads it after every change. ``python -m website
--wifi`` also lets a phone on the same Wi-Fi open it.
"""

from __future__ import annotations

import argparse
import socket

from website import create_app, engine


def _own_address() -> str:
    """This computer's address on the network. Nothing is sent to find it."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))
        return str(probe.getsockname()[0])


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m website")
    parser.add_argument("--wifi", action="store_true", help="for a phone nearby too")
    parser.add_argument("--port", type=int, default=5000)
    given = parser.parse_args()
    print(f"Strideo is at http://127.0.0.1:{given.port}  (Ctrl+C stops it)")
    if given.wifi:
        engine.get_ready()
        print(f"On your phone: http://{_own_address()}:{given.port}")
    # Never the reloader on the network: its error page can run code.
    create_app().run(
        host="0.0.0.0" if given.wifi else "127.0.0.1",
        port=given.port,
        debug=not given.wifi,
        threaded=True,
    )


if __name__ == "__main__":
    main()
