"""Launch the Workbench with a standard or bundled Python interpreter."""

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "native-site"), str(ROOT / "tools" / "weather-site"),
                str(ROOT / "model-provider")]

if __name__ == "__main__":
    try:
        from native_workbench.window import main

        sys.exit(main())
    except Exception:
        if sys.stderr is not None:
            traceback.print_exc()
        elif sys.platform == "win32":
            from ctypes import windll

            windll.user32.MessageBoxW(None, traceback.format_exc(), "Workbench startup failed", 0x10)
        sys.exit(1)
