"""`python -m app` starts the server. HOST (default 127.0.0.1) and PORT (default 8080) can be set."""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))
