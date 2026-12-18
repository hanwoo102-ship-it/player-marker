"""Desktop-icon launcher: no console window; errors go to a log file next to the venv."""
import os, sys, traceback
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
log = os.path.join(os.environ.get("LOCALAPPDATA", here), "FootballMotion", "app.log")
os.makedirs(os.path.dirname(log), exist_ok=True)
sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)
try:
    import socket, webbrowser
    s = socket.socket()
    if s.connect_ex(("127.0.0.1", 7861)) == 0:      # already running -> just open the page
        webbrowser.open("http://127.0.0.1:7861")
        sys.exit(0)
    s.close()
    from footballmotion.app import main
    main()
except SystemExit:
    pass
except Exception:
    traceback.print_exc()
    import ctypes
    ctypes.windll.user32.MessageBoxW(0, "실행 중 문제가 생겼어요.\n" + log, "축구 모션그래픽", 0x10)
