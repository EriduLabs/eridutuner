let currentDatasetId = null;

function switchTab(tabId) {
    document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.nav li').forEach(el => el.classList.remove('active'));
    
    document.getElementById(tabId).classList.add('active');
    event.currentTarget.classList.add('active');
    
    if (tabId === 'jobs') fetchJobs();
}

async function uploadDataset() {
    const fileInput = document.getElementById('datasetInput');
    if (!fileInput.files[0]) return alert("Please select a file.");
    
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    
    const resEl = document.getElementById('uploadResult');
    resEl.innerText = "Processing dataset...";
    
    try {
        const res = await fetch('/api/datasets', { method: 'POST', body: formData });
        const data = await res.json();
        if (res.ok) {
            currentDatasetId = data.id;
            resEl.innerText = `Success: Loaded ${data.row_count} rows. Dataset ID: ${data.id}`;
        } else {
            resEl.innerText = `Error: ${data.detail}`;
        }
    } catch (e) {
        resEl.innerText = `Error connecting to EriduTuner API.`;
    }
}

async function startTuning() {
    if (!currentDatasetId) return alert("Please upload and process a dataset first.");
    
    const baseModel = document.getElementById('baseModel').value;
    const epochs = document.getElementById('epochs').value;
    const rank = document.getElementById('rank').value;
    const threads = document.getElementById('threads').value;
    
    const formData = new FormData();
    formData.append("base_model", baseModel);
    formData.append("dataset_id", currentDatasetId);
    formData.append("epochs", epochs);
    formData.append("rank", rank);
    formData.append("threads", threads);
    formData.append("learning_rate", "0.0002");
    
    const resEl = document.getElementById('tuneResult');
    resEl.innerText = "Initiating Thread Governor & starting job...";
    
    try {
        const res = await fetch('/api/jobs', { method: 'POST', body: formData });
        const data = await res.json();
        if (res.ok) {
            resEl.innerText = `Job started! ID: ${data.job_id}. Switching to monitor...`;
            setTimeout(() => switchTab('jobs'), 1500);
        } else {
            resEl.innerText = `Error: ${data.detail}`;
        }
    } catch (e) {
        resEl.innerText = `Error connecting to EriduTuner API.`;
    }
}

async function fetchJobs() {
    const list = document.getElementById('jobList');
    try {
        const res = await fetch('/api/jobs');
        const jobs = await res.json();
        
        list.innerHTML = jobs.map(j => {
            let meta = {};
            try { meta = JSON.parse(j.meta_json); } catch(e){}
            
            let html = `
                <div class="job-card">
                    <h4>Job: ${j.id.substring(0,8)}... <span style="color:var(--text-muted);font-size:12px;">(${j.status})</span></h4>
                    <p style="font-size:14px;margin:4px 0;">Base: ${j.base_model} | Rank: ${j.rank} | Threads: ${j.threads}</p>
            `;
            if (j.status === 'RUNNING') {
                html += `
                    <p style="font-size:13px;color:var(--success);margin:4px 0;">Loss: ${meta.loss || 'N/A'} | Step: ${meta.step || 0}</p>
                    <div class="progress-bar"><div class="progress-fill" style="width: ${meta.progress || 0}%"></div></div>
                `;
            } else if (j.status === 'SUCCEEDED') {
                html += `<p style="font-size:13px;color:var(--success);margin:4px 0;">Tuning Complete! Adapter saved.</p>`;
            } else if (j.status === 'FAILED') {
                html += `<p style="font-size:13px;color:#ef4444;margin:4px 0;">Error: ${meta.error || 'Unknown failure'}</p>`;
            }
            html += `</div>`;
            return html;
        }).join('');
        
    } catch (e) {
        list.innerHTML = "Error fetching jobs.";
    }
}

// Auto-poll jobs if tab is active
setInterval(() => {
    if(document.getElementById('jobs').classList.contains('active')) fetchJobs();
}, 2000);

async function ingestMemory() {
    const text = document.getElementById('memoryText').value;
    if (!text) return alert("Please enter some text.");
    
    const resEl = document.getElementById('memoryResult');
    resEl.innerText = "Ingesting into short-term buffer...";
    
    try {
        const res = await fetch('/api/memory/ingest', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text, source: "ui_manual" })
        });
        const data = await res.json();
        if (res.ok) {
            resEl.innerText = data.message;
            document.getElementById('memoryText').value = "";
        } else {
            resEl.innerText = `Error: ${data.detail}`;
        }
    } catch (e) {
        resEl.innerText = "Error connecting to EriduTuner API.";
    }
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const query = input.value;
    if (!query) return;
    
    const history = document.getElementById('chatHistory');
    history.innerHTML += `<div class="chat-msg user"><b>You:</b> ${query}</div>`;
    input.value = "";
    
    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query: query })
        });
        const data = await res.json();
        if (res.ok) {
            // Sysadmin output may contain the internal loading texts, we just show it all
            history.innerHTML += `<div class="chat-msg ai" style="white-space: pre-wrap;"><b>Sysadmin:</b><br/>${data.response}</div>`;
        } else {
            history.innerHTML += `<div class="chat-msg error"><b>Error:</b> ${data.detail}</div>`;
        }
    } catch (e) {
        history.innerHTML += `<div class="chat-msg error"><b>Error connecting to EriduTuner API.</b></div>`;
    }
    history.scrollTop = history.scrollHeight;
}
