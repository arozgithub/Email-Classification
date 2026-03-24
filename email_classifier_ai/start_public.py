"""
start_public.py
---------------
Starts the Streamlit dashboard and exposes it publicly via an ngrok tunnel.

Usage
-----
Basic (free ngrok account, no auth token needed for a single tunnel):
    python start_public.py

With a personal ngrok auth token (required for custom domains, more
connections, or if ngrok prompts for login):
    python start_public.py --auth-token <YOUR_NGROK_AUTH_TOKEN>

With a specific port (default is 8501):
    python start_public.py --port 8502

Get a free auth token at: https://dashboard.ngrok.com/get-started/your-authtoken
"""

import argparse
import subprocess
import sys
import time
import os
import signal

# ── pyngrok availability check ────────────────────────────────────
try:
    from pyngrok import ngrok, conf
except ImportError:
    print("[ERROR] pyngrok is not installed.")
    print("        Run:  pip install pyngrok")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Streamlit + ngrok tunnel")
    parser.add_argument(
        "--auth-token",
        default=os.getenv("NGROK_AUTH_TOKEN", ""),
        help="ngrok auth token (or set NGROK_AUTH_TOKEN env var)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Streamlit port (default: 8501)",
    )
    args = parser.parse_args()

    port = args.port

    # ── 1. Configure ngrok ────────────────────────────────────────
    if args.auth_token:
        conf.get_default().auth_token = args.auth_token
        print(f"[ngrok] Auth token configured.")
    else:
        print("[ngrok] No auth token supplied — using anonymous tunnel.")
        print("        If ngrok requires sign-in, run with --auth-token <token>")
        print("        Free tokens: https://dashboard.ngrok.com/get-started/your-authtoken")
        print()

    # ── 2. Start Streamlit as a background subprocess ─────────────
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dashboard  = os.path.join(script_dir, "dashboard.py")

    streamlit_cmd = [
        sys.executable, "-m", "streamlit", "run", dashboard,
        "--server.port", str(port),
        "--server.headless", "true",     # no auto browser-open
        "--server.address", "localhost",
    ]

    print(f"[Streamlit] Starting on port {port} …")
    streamlit_proc = subprocess.Popen(
        streamlit_cmd,
        cwd=script_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    # Wait until Streamlit is ready
    ready = False
    for _ in range(30):          # up to ~15 seconds
        time.sleep(0.5)
        if streamlit_proc.poll() is not None:
            # Process exited early — print whatever it said
            out, _ = streamlit_proc.communicate()
            print("[Streamlit] Process exited unexpectedly:")
            print(out)
            sys.exit(1)
        # Peek at output for the "You can now view" line
        try:
            line = streamlit_proc.stdout.readline()
            if line:
                sys.stdout.write("[Streamlit] " + line)
                sys.stdout.flush()
            if "You can now view" in (line or "") or "Network URL" in (line or ""):
                ready = True
                break
        except Exception:
            pass

    if not ready:
        # Give it a couple more seconds regardless
        time.sleep(2)

    print(f"\n[Streamlit] Running at http://localhost:{port}")

    # ── 3. Open ngrok tunnel ──────────────────────────────────────
    print(f"[ngrok]     Opening tunnel to port {port} …")
    try:
        tunnel = ngrok.connect(port, "http")
    except Exception as exc:
        print(f"[ngrok] Failed to open tunnel: {exc}")
        streamlit_proc.terminate()
        sys.exit(1)

    public_url = tunnel.public_url
    # Prefer https if available
    if public_url.startswith("http://"):
        public_url = public_url.replace("http://", "https://", 1)

    print()
    print("=" * 60)
    print("  PUBLIC URL (share this link):")
    print(f"  {public_url}")
    print("=" * 60)
    print()
    print("Press Ctrl+C to stop the server and close the tunnel.\n")

    # ── 4. Stream Streamlit output until Ctrl+C ───────────────────
    def _shutdown(sig=None, frame=None):
        print("\n[Shutdown] Closing ngrok tunnel …")
        ngrok.disconnect(tunnel.public_url)
        ngrok.kill()
        print("[Shutdown] Stopping Streamlit …")
        streamlit_proc.terminate()
        try:
            streamlit_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            streamlit_proc.kill()
        print("[Shutdown] Done.")
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        while True:
            if streamlit_proc.poll() is not None:
                print("[Streamlit] Process ended unexpectedly.")
                break
            line = streamlit_proc.stdout.readline()
            if line:
                sys.stdout.write("[Streamlit] " + line)
                sys.stdout.flush()
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        _shutdown()


if __name__ == "__main__":
    main()
