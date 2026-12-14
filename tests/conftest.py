import os

# Existing API/queue/e2e tests run without the 208 MB model.
os.environ.setdefault("ALLOW_OPENCV_FALLBACK", "true")
