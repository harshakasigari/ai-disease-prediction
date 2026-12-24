import os

# For development only. Before deploying, set a long random SECRET_KEY in the environment.
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me-before-deploying")
ALGORITHM = "HS256"
TOKEN_MINUTES = 60 * 8