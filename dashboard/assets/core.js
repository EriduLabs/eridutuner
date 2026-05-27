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
