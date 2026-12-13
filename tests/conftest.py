import os
import tempfile

data = tempfile.TemporaryDirectory()
os.environ["MODEL_DATA"] = data.name
os.environ["MODE"] = "local"
os.environ.pop("DATABASE_URL", None)
os.environ.pop("REDIS_URL", None)
