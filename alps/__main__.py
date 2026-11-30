import faulthandler

# A crash in native code (torch, OpenCV, matplotlib, BLAS) kills the process
# with no Python traceback; this prints every thread's Python stack first.
faulthandler.enable()

from alps.cli import main  # noqa: E402

main()
