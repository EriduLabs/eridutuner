from fastapi import APIRouter
from mcp.server import Server
from mcp.types import Tool, TextContent
from eridutuner.data_store.database import Database
import json

router = APIRouter()
mcp = Server("EriduTuner")

@mcp.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="get_job_status",
            description="Get the real-time status and loss metrics of a fine-tuning job.",
            inputSchema={
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"]
            }
        ),
        Tool(
            name="install_model",
            description="Autonomously downloads open-weight models natively into the local isolated directory.",
            inputSchema={
                "type": "object",
                "properties": {"model_name": {"type": "string"}},
                "required": ["model_name"]
            }
        ),
        Tool(
            name="train_model",
            description="Trigger the proprietary Thread-Governed PyTorch CPU Training Loop.",
            inputSchema={
                "type": "object",
                "properties": {
                    "dataset_id": {"type": "string"},
                    "model_name": {"type": "string"}
                },
                "required": ["dataset_id", "model_name"]
            }
        )
    ]

@mcp.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "get_job_status":
        job = Database.get_job(arguments["job_id"])
        if not job:
            return [TextContent(type="text", text="Job not found.")]
        return [TextContent(type="text", text=json.dumps(job))]
        
    elif name == "install_model":
        model_name = arguments["model_name"]
        # Trigger offline download exactly as the CLI does
        import os
        from huggingface_hub import snapshot_download
        local_dir = os.path.join(os.getcwd(), "models", model_name.replace("/", "_"))
        os.makedirs(local_dir, exist_ok=True)
        try:
            snapshot_download(repo_id=model_name, local_dir=local_dir, local_files_only=False)
            return [TextContent(type="text", text=f"Success! Model {model_name} provisioned offline at {local_dir}.")]
        except Exception as e:
            return [TextContent(type="text", text=f"Error provisioning model: {str(e)}")]
            
    elif name == "train_model":
        from eridutuner.pipeline.gguf_compiler import GGUFCompiler
        from eridutuner.engine.gguf_trainer import GGUFTrainer
        import os
        
        dataset_id = arguments["dataset_id"]
        model_name = arguments["model_name"]
        
        dataset_meta = Database.get_dataset(dataset_id)
        if not dataset_meta:
            return [TextContent(type="text", text="Dataset ID not found.")]
            
        compiled_txt = os.path.join(os.getcwd(), "data", f"{dataset_id}.txt")
        GGUFCompiler.compile_to_txt(dataset_meta["path"], compiled_txt)
        
        job_id = Database.create_job(model_name, dataset_id, epochs=1, lr=2e-4, rank=4, threads=4)
        
        GGUFTrainer.start_job(job_id, model_name, compiled_txt, epochs=1, threads=4)
        return [TextContent(type="text", text=f"Background Native C++ GGUF Training Triggered! Job ID: {job_id}")]
        
    else:
        raise ValueError(f"Unknown tool: {name}")

# We will export the app binding function to server.py
def bind_mcp_to_app(app):
    from mcp.server.sse import SseServerTransport
    from starlette.requests import Request
    
    # Simple SSE endpoint wrapper for FastAPI
    sse_transport = SseServerTransport("/mcp/messages")
    
    @app.get("/mcp/sse")
    async def sse_endpoint(request: Request):
        async with sse_transport.connect_sse(request.scope, request.receive, request._send) as (read_stream, write_stream):
            await mcp.run(read_stream, write_stream, mcp.create_initialization_options())
