import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from eridutuner.api.routes_job import router as job_router
from eridutuner.api.routes_mcp import bind_mcp_to_app
import mimetypes

app = FastAPI(title="EriduTuner API")

# Setup CORS for development
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include REST routes
app.include_router(job_router)

# Bind MCP Server
bind_mcp_to_app(app)

# Serve Frontend Dashboard
os.makedirs("dashboard/assets", exist_ok=True)

@app.get("/")
def read_root():
    path = os.path.join(os.getcwd(), "dashboard", "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    return {"message": "EriduTuner Engine is running, but dashboard/index.html is missing."}

app.mount("/assets", StaticFiles(directory="dashboard/assets"), name="assets")

print("[EriduTuner] FastAPI Server Initialized.")
