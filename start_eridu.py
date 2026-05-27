import uvicorn
import os

if __name__ == "__main__":
    print("==================================================")
    print(" EriduTuner Engine Starting...")
    print(" Proprietary CPU Optimization Layer Active.")
    print("==================================================")
    # Start the FastAPI server on port 8000
    uvicorn.run("eridutuner.api.server:app", host="0.0.0.0", port=8000, reload=True)
