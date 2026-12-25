"""支持通过 `python -m geoloc_tool ...` 直接调用命令行。"""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
