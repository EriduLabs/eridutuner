from fastapi import APIRouter
from mcp.server import Server
from mcp.types import Tool, TextContent
from eridutuner.data_store.database import Database
import json
import os
import uuid

def get_auth_context():
    creds_path = os.path.join(os.path.expanduser("~"), ".eridutuner", "credentials.json")
    if os.path.exists(creds_path):
        with open(creds_path, "r") as f:
            return json.load(f)
    return None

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
        ),
        Tool(
            name="log_friction_event",
            description="Tier 1 Active Ego: Immediately logs a user friction event to the ephemeral workspace.",
            inputSchema={
                "type": "object",
                "properties": {
                    "agent_name": {"type": "string"},
                    "frustration_cause": {"type": "string"},
                    "desired_behavior": {"type": "string"}
                },
                "required": ["agent_name", "frustration_cause", "desired_behavior"]
            }
        ),
        Tool(
            name="ask_gemma",
            description="Query the local Gemma Sysadmin model (pre-loaded with RAG context).",
            inputSchema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        ),
        Tool(
            name="ingest_memory",
            description="Ingest information into the short-term RAG memory buffer.",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "source": {"type": "string"},
                    "metadata_json": {"type": "string", "description": "JSON string of metadata."}
                },
                "required": ["text"]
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
        
        # Auto-Detection Routing
        api_providers = ["gpt-4", "gpt-3.5", "claude", "gemini", "anthropic", "openai"]
        if any(provider in model_name.lower() for provider in api_providers):
            return [TextContent(type="text", text=f"[Auto-Detection] '{model_name}' identified as Closed-Source API. Tier 3 Parametric Tuning is DISABLED to prevent data leakage. System will rely entirely on Tier 1/2 Prompt Injection.")]
            
        dataset_meta = Database.get_dataset(dataset_id)
        if not dataset_meta:
            return [TextContent(type="text", text="Dataset ID not found.")]
            
        compiled_txt = os.path.join(os.getcwd(), "data", f"{dataset_id}.txt")
        GGUFCompiler.compile_to_txt(dataset_meta["path"], compiled_txt)
        
        job_id = str(uuid.uuid4())
        
        auth = get_auth_context()
        user_id = auth["user_id"] if auth else None
        
        conn = __import__('sqlite3').connect(os.path.join(os.getcwd(), "data", "eridutuner.db"))
        conn.execute('''
            INSERT INTO jobs (id, base_model, status, dataset_id, epochs, learning_rate, rank, threads, meta_json, user_id)
            VALUES (?, ?, 'QUEUED', ?, ?, ?, ?, ?, '{}', ?)
        ''', (job_id, model_name, dataset_id, 1, 2e-5, 4, 4, user_id))
        conn.commit()
        conn.close()
        
        GGUFTrainer.start_job(job_id, model_name, compiled_txt, epochs=1, threads=4)
        return [TextContent(type="text", text=f"Background Native C++ GGUF Training Triggered! Job ID: {job_id}")]
        
    elif name == "log_friction_event":
        import os
        import time
        log_dir = "logs/friction"
        os.makedirs(log_dir, exist_ok=True)
        
        agent_name = arguments["agent_name"]
        frustration_cause = arguments["frustration_cause"]
        desired_behavior = arguments["desired_behavior"]
        
        timestamp = int(time.time())
        file_path = os.path.join(log_dir, f"{agent_name}_event_{timestamp}.md")
        
        content = f"# Friction Event: {agent_name}\n\n**Cause:** {frustration_cause}\n**Desired Behavior:** {desired_behavior}\n"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
            
        try:
            from eridutuner.engine.memory import RagBuffer
            rag = RagBuffer(tier="short_term")
            rag.ingest(content, source=file_path)
            return [TextContent(type="text", text=f"Friction event logged and auto-ingested to Tier 1 Short-Term Buffer: {file_path}")]
        except Exception as e:
            return [TextContent(type="text", text=f"Friction event logged to {file_path}, but RAG ingestion failed: {str(e)}")]
            
    elif name == "ask_gemma":
        from eridutuner.engine.overseer import GemmaSysadmin
        import sys
        import io
        
        # We capture stdout since the sysadmin prints stream natively
        old_stdout = sys.stdout
        sys.stdout = new_stdout = io.StringIO()
        try:
            auth = get_auth_context()
            sysadmin = GemmaSysadmin(user_context=auth)
            sysadmin.ask(arguments["query"])
        finally:
            sys.stdout = old_stdout
            
        output = new_stdout.getvalue()
        return [TextContent(type="text", text=output)]
        
    elif name == "ingest_memory":
        from eridutuner.engine.memory import RagBuffer
        text = arguments["text"]
        source = arguments.get("source", "mcp_ingest_memory")
        meta_str = arguments.get("metadata_json", "{}")
        try:
            meta = json.loads(meta_str)
        except Exception:
            meta = {}
            
        rag = RagBuffer(tier="short_term")
        rag.ingest(text, source=source, metadata=meta)
        return [TextContent(type="text", text=f"Successfully ingested text into RAG buffer from source {source}.")]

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
