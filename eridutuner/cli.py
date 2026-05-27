import typer
import time
import os
import json
import hashlib
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from typing import Optional

# Initialize Typer App and Rich Console
app = typer.Typer(help="EriduTuner: Proprietary Headless LLM Middleware", add_completion=False)
console = Console()

def get_auth_context():
    creds_path = os.path.join(os.path.expanduser("~"), ".eridutuner", "credentials.json")
    if os.path.exists(creds_path):
        with open(creds_path, "r") as f:
            return json.load(f)
    return None

def set_auth_context(username, pat_token, user_id):
    creds_dir = os.path.join(os.path.expanduser("~"), ".eridutuner")
    os.makedirs(creds_dir, exist_ok=True)
    with open(os.path.join(creds_dir, "credentials.json"), "w") as f:
        json.dump({"username": username, "pat_token": pat_token, "user_id": user_id}, f)

@app.command()
def install_model(model_name: str, filename: str = None):
    """
    Autonomously downloads open-weight GGUF models securely to local storage.
    If filename is provided, downloads only that specific GGUF file.
    """
    console.print(Panel.fit(f"[bold cyan]Provisioning Model: {model_name}[/bold cyan]"))
    local_dir = os.path.join(os.getcwd(), "models")
    os.makedirs(local_dir, exist_ok=True)
    
    # Simulate the huggingface_hub snapshot download for the CLI UX
    with Progress(
        SpinnerColumn("line"),
        TextColumn("[progress.description]{task.description}"),
        transient=False,
    ) as progress:
        task1 = progress.add_task("[cyan]Connecting to Hugging Face Hub...", total=None)
        
        try:
            from huggingface_hub import hf_hub_download, snapshot_download
            import time
            time.sleep(1) # Fake connection delay for UX
            
            if filename:
                progress.update(task1, description=f"[cyan]Downloading {filename}...")
                downloaded_path = hf_hub_download(repo_id=model_name, filename=filename, local_dir=local_dir, local_dir_use_symlinks=False)
                console.print(f"\n[bold green][OK] Model {filename} successfully provisioned to offline storage.[/bold green]")
                console.print(f"[dim]Path: {downloaded_path}[/dim]")
            else:
                progress.update(task1, description=f"[cyan]Downloading entire repository (Not recommended for GGUF)...")
                snapshot_download(repo_id=model_name, local_dir=local_dir, local_files_only=False)
                console.print(f"\n[bold green][OK] Repository {model_name} successfully provisioned to offline storage.[/bold green]")
                console.print(f"[dim]Path: {local_dir}[/dim]")
                
        except ImportError:
            console.print("[bold yellow]⚠ Missing 'huggingface_hub' dependency. Please run pip install huggingface_hub[/bold yellow]")
        except Exception as e:
            console.print(f"[bold red][ERROR] Failed to install model: {str(e)}[/bold red]")


@app.command()
def train(dataset: str, model: str = "models/model.gguf", epochs: int = 1, threads: int = 4):
    """
    Trigger the ultra-lightweight PyTorch GGUF CPU Training Loop.
    """
    console.print(Panel.fit("[bold magenta]EriduTuner PyTorch GGUF Engine[/bold magenta]"))
    console.print(f" Dataset JSON: [white]{dataset}[/white]")
    console.print(f" Model Path: [white]{model}[/white]")
    console.print(f" CPU Threads: [white]Locked to {threads} physical cores[/white]\n")
    
    from eridutuner.engine.trainer import EriduTrainer
    from eridutuner.data_store.database import Database
    import uuid
    import json
    
    auth = get_auth_context()
    user_id = auth["user_id"] if auth else None
    
    # Store job in database
    job_id = str(uuid.uuid4())
    conn = __import__('sqlite3').connect(os.path.join(os.getcwd(), "data", "eridutuner.db"))
    conn.execute('''
        INSERT INTO jobs (id, base_model, status, dataset_id, epochs, learning_rate, rank, threads, meta_json, user_id)
        VALUES (?, ?, 'QUEUED', ?, ?, ?, ?, ?, '{}', ?)
    ''', (job_id, model, dataset, epochs, 2e-5, 4, threads, user_id))
    conn.commit()
    conn.close()

    console.print(f"[magenta]Launching PyTorch Dequantization Subsystem...[/magenta]")
    
    # Trigger background PyTorch execution
    EriduTrainer.start_job(job_id, model, dataset, epochs, threads)
    
    # Poll status for the CLI progress bar
    output_dir = os.path.join(os.getcwd(), "data", "jobs", job_id)
    status_file = os.path.join(output_dir, "status.json")
    
    with Progress() as progress:
        task = progress.add_task("[cyan]Initializing...", total=100)
        while True:
            time.sleep(1)
            if os.path.exists(status_file):
                try:
                    with open(status_file, 'r') as f:
                        status = json.load(f)
                    
                    step_text = status["meta"].get("step", "Training...")
                    progress.update(task, description=f"[cyan]{step_text}")
                    
                    if status["status"] == "SUCCEEDED":
                        progress.update(task, completed=100)
                        break
                    elif status["status"] == "FAILED":
                        console.print(f"\n[bold red][ERROR] {status['meta'].get('error')}[/bold red]")
                        return
                    else:
                        progress.update(task, completed=status["meta"].get("progress", 0))
                except Exception:
                    pass
            
    console.print("\n[bold green][OK] PyTorch LoRA Adapter successfully compiled and saved.[/bold green]")


@app.command()
def serve(mode: str = typer.Option("ui", help="Select 'ui' for Web Dashboard or 'mcp' for Headless SSE Server")):
    """
    Starts the local server.
    """
    if mode == "ui":
        console.print("[bold blue]Starting EriduTuner Web Dashboard on port 8000...[/bold blue]")
        os.system("python start_eridu.py")
    elif mode == "mcp":
        console.print("[bold yellow]Starting EriduTuner Headless MCP Server over stdio...[/bold yellow]")
        os.system("python -m eridutuner")
    else:
        console.print("[bold red]Invalid mode. Use 'ui' or 'mcp'.[/bold red]")

@app.command()
def init(agent: str):
    """Initializes memory tracking for a specific agent."""
    console.print(f"[bold cyan]Initializing cognitive memory for agent: {agent}[/bold cyan]")
    os.makedirs(f"data/agents/{agent}", exist_ok=True)
    console.print("[OK] Agent initialized successfully.")

@app.command()
def memory(ingest: str, tier: str = "short-term"):
    """Forces the ingestion of a user-frustration pass-off into the RAG buffer."""
    from eridutuner.engine.memory import RagBuffer
    console.print(f"[bold yellow]Ingesting memory to {tier} tier...[/bold yellow]")
    if not os.path.exists(ingest):
        console.print(f"[bold red]File not found: {ingest}[/bold red]")
        return
        
    with open(ingest, 'r', encoding='utf-8') as f:
        content = f.read()
        
    rag = RagBuffer()
    rag.ingest(content, source=ingest)
    console.print(f"[bold green][OK] Pass-off successfully stored in local vector DB.[/bold green]")

@app.command()
def consolidate(target: str, method: str = "raft-cpu", auto_swap: bool = False):
    """Initiates the background Parametric Consolidation (Sleep Cycle)."""
    from eridutuner.engine.raft import RaftOrchestrator
    console.print(f"[bold magenta]Starting sleep cycle via {method}...[/bold magenta]")
    RaftOrchestrator.consolidate(target)

@app.command()
def login(username: str = typer.Option(..., prompt=True), password: str = typer.Option(..., prompt=True, hide_input=True)):
    """Logs in and stores a PAT token securely in the local CLI environment."""
    from eridutuner.data_store.database import Database
    pwd_hash = hashlib.sha256(password.encode()).hexdigest()
    user = Database.verify_user(username, pwd_hash)
    if user:
        set_auth_context(user["username"], user["pat_token"], user["id"])
        console.print(f"[bold green]Successfully logged in as {username}![/bold green]")
    else:
        console.print("[bold red]Invalid username or password.[/bold red]")

@app.command()
def register(username: str = typer.Option(..., prompt=True), password: str = typer.Option(..., prompt=True, hide_input=True)):
    """Registers a new developer account and provisions a PAT token."""
    from eridutuner.data_store.database import Database
    pwd_hash = hashlib.sha256(password.encode()).hexdigest()
    user = Database.create_user(username, pwd_hash)
    if user:
        set_auth_context(user["username"], user["pat_token"], user["id"])
        console.print(f"[bold green]Account {username} registered successfully![/bold green]")
    else:
        console.print("[bold red]Username already exists.[/bold red]")

@app.command()
def ask(query: str):
    """Ask the embedded Gemma model for pipeline assistance."""
    from eridutuner.engine.overseer import GemmaSysadmin
    auth = get_auth_context()
    sysadmin = GemmaSysadmin(user_context=auth)
    sysadmin.ask(query)

if __name__ == "__main__":
    app()
