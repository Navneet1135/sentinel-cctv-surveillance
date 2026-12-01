// Sentinel CCTV - Dashboard Client Logic (Django)
let currentFilter = 'all';
let currentAlerts = [];
let selectedAlertForAdapt = null;

function getCsrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  if (meta && meta.content) return meta.content;
  const match = document.cookie.match(/csrftoken=([^;]+)/);
  return match ? match[1] : '';
}

// On Page Load
document.addEventListener('DOMContentLoaded', () => {
  loadDashboardData();
  loadFaces();
  loadModelsAndSettings();
  setInterval(loadDashboardData, 4000);

  // Forms
  const camForm = document.getElementById('formAddCamera');
  if (camForm) camForm.addEventListener('submit', handleAddCamera);

  const faceForm = document.getElementById('formAddFace');
  if (faceForm) faceForm.addEventListener('submit', handleAddFace);

  const settingsForm = document.getElementById('formDetectionSettings');
  if (settingsForm) settingsForm.addEventListener('submit', handleSaveSettings);

  const susSlider = document.getElementById('inpSusThresh');
  if (susSlider) susSlider.addEventListener('input', e => {
    const lbl = document.getElementById('lblSusThresh');
    if (lbl) lbl.innerText = parseFloat(e.target.value).toFixed(2);
  });

  const faceSlider = document.getElementById('inpFaceThresh');
  if (faceSlider) faceSlider.addEventListener('input', e => {
    const lbl = document.getElementById('lblFaceThresh');
    if (lbl) lbl.innerText = e.target.value;
  });

  const btnAudio = document.getElementById('btnTestAudio');
  if (btnAudio) btnAudio.addEventListener('click', handleTestAudio);
});

// Toggle Drawers
function toggleDrawer(id) {
  const el = document.getElementById(id);
  const icon = document.getElementById(id + 'Icon');
  if (!el) return;
  if (el.style.display === 'none' || el.style.display === '') {
    el.style.display = 'block';
    if (icon) {
      icon.classList.remove('fa-plus');
      icon.classList.add('fa-minus');
    }
  } else {
    el.style.display = 'none';
    if (icon) {
      icon.classList.remove('fa-minus');
      icon.classList.add('fa-plus');
    }
  }
}

// Fetch and Render Cameras & Alerts
async function loadDashboardData() {
  try {
    const [camsRes, alertsRes] = await Promise.all([
      fetch('/api/cameras'),
      fetch('/api/alerts')
    ]);

    if (!camsRes.ok || !alertsRes.ok) {
      console.warn("Sync response not OK:", camsRes.status, alertsRes.status);
      return;
    }

    const cameras = await camsRes.json();
    const alerts = await alertsRes.json();

    currentAlerts = Array.isArray(alerts) ? alerts : [];
    renderCameras(Array.isArray(cameras) ? cameras : []);
    renderAlerts(currentAlerts);

    // Update Stats
    const onlineCams = (cameras || []).filter(c => c.status === 'ONLINE').length;
    const statFeeds = document.getElementById('statFeeds');
    if (statFeeds) statFeeds.innerText = `${onlineCams} / ${cameras.length}`;

    const camCount = document.getElementById('camCount');
    if (camCount) camCount.innerText = cameras.length;

    const criticals = (currentAlerts || []).filter(a => (a.severity || '').toLowerCase() === 'critical').length;
    const statCrit = document.getElementById('statCritical');
    if (statCrit) statCrit.innerText = criticals;

    const alertCount = document.getElementById('alertCount');
    if (alertCount) alertCount.innerText = criticals;

  } catch (err) {
    console.error("Dashboard sync error:", err);
  }
}

// Render Camera Streams
function renderCameras(cameras) {
  const container = document.getElementById('cameraMatrix');
  if (!container) return;

  if (cameras.length === 0) {
    container.innerHTML = `
      <div class="no-cameras-box">
        <i class="fa-solid fa-video-slash fa-3x"></i>
        <h3>No Cameras Connected</h3>
        <p>Please expand the connect panel above to link your Webcam (<strong>0</strong>) or Demo video (<strong>sample:demo.mp4</strong>).</p>
      </div>`;
    return;
  }

  let html = '';
  cameras.forEach(cam => {
    html += `
      <div class="camera-card" id="camera-card-${cam.id}">
        <div class="camera-card-header">
          <div class="camera-card-title">
            <i class="fa-solid fa-video text-secondary"></i> ${cam.name}
            <span class="live-badge" style="display:inline-flex; margin-left: 8px;">
              <span class="dot"></span> ${cam.status || 'ONLINE'}
            </span>
          </div>
          <button class="btn btn-sm" style="background:#ef4444; color:white; border:none; padding:4px 10px; border-radius:4px; cursor:pointer;" onclick="handleDeleteCamera(${cam.id})">
            <i class="fa-solid fa-trash"></i> Disconnect
          </button>
        </div>
        <img src="/stream/${cam.id}" alt="${cam.name} stream" class="camera-card-stream" onerror="this.onerror=null; this.src='https://placehold.co/640x360/0a0e17/64748b?text=Connecting+Stream...';">
      </div>`;
  });
  container.innerHTML = html;
}

// Add Camera
async function handleAddCamera(e) {
  e.preventDefault();
  const nameInput = document.getElementById('camName');
  const urlInput = document.getElementById('camUrl');
  const name = nameInput.value.trim();
  const stream_url = urlInput.value.trim();
  if (!stream_url) return;

  try {
    const res = await fetch('/api/cameras', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-CSRFToken': getCsrfToken()
      },
      body: JSON.stringify({ name, stream_url })
    });
    const data = await res.json();
    if (!res.ok) {
      alert("Error: " + (data.error || "Failed to add camera stream."));
      return;
    }
    nameInput.value = '';
    urlInput.value = '';
    toggleDrawer('streamDrawer');
    await loadDashboardData();
  } catch (err) {
    alert("Request failed: " + err.message);
  }
}

// Delete Camera - FIXED: DOES NOT LOG OUT USER!
async function handleDeleteCamera(id) {
  if (!confirm("Are you sure you want to disconnect this camera stream?")) return;
  try {
    const res = await fetch(`/api/cameras/${id}`, {
      method: 'DELETE',
      headers: {
        'X-CSRFToken': getCsrfToken()
      }
    });

    if (res.ok) {
      // Remove element directly from DOM
      const card = document.getElementById(`camera-card-${id}`);
      if (card) card.remove();
      // Reload updated camera list
      await loadDashboardData();
    } else {
      const errData = await res.json().catch(() => ({}));
      alert("Failed to disconnect camera: " + (errData.error || res.statusText));
    }
  } catch (err) {
    console.error("Disconnect camera error:", err);
    alert("Disconnect camera network error: " + err.message);
  }
}

// Render Alerts & Filter
function setFilter(filter) {
  currentFilter = filter;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  if (event && event.target) {
    event.target.classList.add('active');
  }
  filterAlerts();
}

function filterAlerts() {
  const searchInput = document.getElementById('threatSearch');
  const term = searchInput ? searchInput.value.toLowerCase() : '';
  const filtered = currentAlerts.filter(a => {
    const matchFilter = (currentFilter === 'all') || ((a.severity || '').toLowerCase() === currentFilter.toLowerCase());
    const matchSearch = (a.alert_type || a.alertType || '').toLowerCase().includes(term) ||
                        (a.message || '').toLowerCase().includes(term);
    return matchFilter && matchSearch;
  });
  renderAlerts(filtered);
}

function renderAlerts(alerts) {
  // Update badge counts
  const allCount = currentAlerts.length;
  const critCount = currentAlerts.filter(a => (a.severity || '').toLowerCase() === 'critical').length;
  const warnCount = currentAlerts.filter(a => (a.severity || '').toLowerCase() === 'warning').length;
  const infoCount = currentAlerts.filter(a => (a.severity || '').toLowerCase() === 'info').length;

  const elAll = document.getElementById('countAll'); if (elAll) elAll.innerText = allCount;
  const elCrit = document.getElementById('countCrit'); if (elCrit) elCrit.innerText = critCount;
  const elWarn = document.getElementById('countWarn'); if (elWarn) elWarn.innerText = warnCount;
  const elInfo = document.getElementById('countInfo'); if (elInfo) elInfo.innerText = infoCount;

  const container = document.getElementById('alertsContainer');
  if (!container) return;

  if (alerts.length === 0) {
    container.innerHTML = '<div class="empty-state">No threats detected or matching filter criteria.</div>';
    return;
  }

  let html = '';
  alerts.forEach(a => {
    const sev = (a.severity || 'warning').toLowerCase();
    const type = a.alert_type || a.alertType || 'Alert';
    const conf = a.confidence ? `${(a.confidence * 100).toFixed(0)}%` : '';
    const imgName = a.image_name || a.imageName;
    const timeStr = a.timestamp ? a.timestamp.replace('T', ' ').substring(0, 19) : '';

    html += `
      <div class="alert-item ${sev}">
        <div class="alert-icon">
          <i class="fa-solid ${sev === 'critical' ? 'fa-triangle-exclamation' : 'fa-bell'}"></i>
        </div>
        <div class="alert-content">
          <div class="alert-title-row">
            <strong>${type}</strong>
            ${conf ? `<span class="badge ${sev}">${conf} Conf</span>` : ''}
          </div>
          <p class="alert-msg">${a.message}</p>
          <div class="alert-meta">
            <span><i class="fa-solid fa-clock"></i> ${timeStr}</span>
            ${a.cameraName ? `<span><i class="fa-solid fa-video"></i> ${a.cameraName}</span>` : ''}
          </div>
        </div>
        ${imgName ? `
          <div class="alert-thumbnail-box">
            <img src="/media/${imgName}" alt="Snapshot" class="alert-thumb" onclick="openAdaptModal('${imgName}')">
            <button class="btn-adapt" onclick="openAdaptModal('${imgName}')" title="Model Adaptation (Figure 12)">
              <i class="fa-solid fa-user-plus"></i> Authorize
            </button>
          </div>
        ` : ''}
      </div>`;
  });

  container.innerHTML = html;
}

// Model Adaptation Modal (Figure 12)
function openAdaptModal(imageName) {
  selectedAlertForAdapt = imageName;
  const modal = document.getElementById('adaptModal');
  const imgPreview = document.getElementById('adaptImgPreview');
  const nameInput = document.getElementById('adaptNameInput');

  if (imgPreview) imgPreview.src = `/media/${imageName}`;
  if (nameInput) nameInput.value = '';
  if (modal) modal.style.display = 'flex';
}

function closeAdaptModal() {
  const modal = document.getElementById('adaptModal');
  if (modal) modal.style.display = 'none';
  selectedAlertForAdapt = null;
}

function confirmIntruderNo() {
  alert("Marked as unauthorized intruder. Intruder alert remains recorded.");
  closeAdaptModal();
}

async function submitAdaptYes() {
  const nameInput = document.getElementById('adaptNameInput');
  const name = nameInput ? nameInput.value.trim() : '';
  if (!name) {
    alert("Please enter the person's name.");
    return;
  }

  const formData = new FormData();
  formData.append('name', name);
  formData.append('image_name', selectedAlertForAdapt);

  try {
    const res = await fetch('/api/adapt-face', {
      method: 'POST',
      headers: {
        'X-CSRFToken': getCsrfToken()
      },
      body: formData
    });
    const data = await res.json();
    if (res.ok) {
      alert(`Success! Model adapted: '${name}' has been added to authorized personnel.`);
      closeAdaptModal();
      loadFaces();
    } else {
      alert("Error: " + (data.error || "Could not adapt model from snapshot."));
    }
  } catch (err) {
    alert("Network error: " + err.message);
  }
}

// Face Enrollment
async function loadFaces() {
  const container = document.getElementById('enrolledFacesContainer');
  if (!container) return;
  try {
    const res = await fetch('/api/faces');
    if (!res.ok) return;
    const people = await res.json();
    if (!Array.isArray(people) || people.length === 0) {
      container.innerHTML = '<span class="text-muted">No authorised people enrolled yet.</span>';
      return;
    }
    let html = '';
    people.forEach(p => {
      html += `
        <span class="face-tag">
          <i class="fa-solid fa-user-check"></i> ${p.name} (${p.samples} samples)
          <i class="fa-solid fa-xmark remove-face" onclick="deleteFace('${p.name}')" title="Delete"></i>
        </span>`;
    });
    container.innerHTML = html;
  } catch (err) {
    console.error("Load faces error:", err);
  }
}

async function handleAddFace(e) {
  e.preventDefault();
  const nameInput = document.getElementById('faceName');
  const fileInput = document.getElementById('facePhotos');
  const name = nameInput.value.trim();
  const files = fileInput.files;

  if (!name || files.length === 0) return;

  const formData = new FormData();
  formData.append('name', name);
  for (let i = 0; i < files.length; i++) {
    formData.append('images', files[i]);
  }

  try {
    const res = await fetch('/api/faces', {
      method: 'POST',
      headers: {
        'X-CSRFToken': getCsrfToken()
      },
      body: formData
    });
    const data = await res.json();
    if (res.ok) {
      alert(`Enrolled '${name}' with ${data.facesSaved} face samples!`);
      nameInput.value = '';
      fileInput.value = '';
      loadFaces();
    } else {
      alert("Error: " + (data.error || "Failed to enrol face."));
    }
  } catch (err) {
    alert("Network error: " + err.message);
  }
}

async function deleteFace(name) {
  if (!confirm(`Remove '${name}' from authorised people?`)) return;
  try {
    const res = await fetch(`/api/faces/${encodeURIComponent(name)}`, {
      method: 'DELETE',
      headers: {
        'X-CSRFToken': getCsrfToken()
      }
    });
    if (res.ok) {
      loadFaces();
    }
  } catch (err) {
    console.error("Delete face error:", err);
  }
}

// Acoustic Shield Test
async function handleTestAudio() {
  const btn = document.getElementById('btnTestAudio');
  if (btn) btn.disabled = true;
  try {
    const res = await fetch('/api/audio/test-event', {
      method: 'POST',
      headers: {
        'X-CSRFToken': getCsrfToken()
      }
    });
    const data = await res.json();
    if (res.ok) {
      const statAudio = document.getElementById('statAudio');
      if (statAudio) statAudio.innerText = "ALERT TRIGGERED (Glass Break)";
      setTimeout(() => {
        if (statAudio) statAudio.innerText = "Monitoring (Normal)";
      }, 5000);
      loadDashboardData();
    }
  } catch (err) {
    console.error("Audio test error:", err);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// AI Models & Detection Settings (Django ORM)
async function loadModelsAndSettings() {
  try {
    const [modelsRes, settingsRes] = await Promise.all([
      fetch('/api/models'),
      fetch('/api/settings')
    ]);
    if (modelsRes.ok) {
      const payload = await modelsRes.json();
      const models = payload.models || [];
      const container = document.getElementById('aiModelsContainer');
      if (container) {
        if (models.length === 0) {
          container.innerHTML = '<span class="text-muted">No trained models registered yet.</span>';
        } else {
          container.innerHTML = models.map(m => `
            <div class="ai-model-card">
              <div class="model-title">
                <span>${m.name}</span>
                <span class="model-acc">${(m.accuracy * 100).toFixed(1)}%</span>
              </div>
              <div class="model-meta">
                <div><strong>Framework:</strong> ${m.framework}</div>
                <div><strong>Dataset:</strong> ${m.datasetName}</div>
                <div><strong>File:</strong> <code>${m.filePath}</code></div>
              </div>
            </div>
          `).join('');
        }
      }
    }
    if (settingsRes.ok) {
      const s = await settingsRes.json();
      const inpSus = document.getElementById('inpSusThresh');
      const lblSus = document.getElementById('lblSusThresh');
      if (inpSus && s.suspiciousThreshold !== undefined) {
        inpSus.value = s.suspiciousThreshold;
        if (lblSus) lblSus.innerText = parseFloat(s.suspiciousThreshold).toFixed(2);
      }
      const inpFace = document.getElementById('inpFaceThresh');
      const lblFace = document.getElementById('lblFaceThresh');
      if (inpFace && s.faceConfidenceThreshold !== undefined) {
        inpFace.value = s.faceConfidenceThreshold;
        if (lblFace) lblFace.innerText = s.faceConfidenceThreshold;
      }
      const chkBeh = document.getElementById('chkBehavior');
      if (chkBeh && s.enableBehaviorDetection !== undefined) chkBeh.checked = s.enableBehaviorDetection;
      const chkMask = document.getElementById('chkMask');
      if (chkMask && s.enableMaskDetection !== undefined) chkMask.checked = s.enableMaskDetection;
      const chkAudio = document.getElementById('chkAudio');
      if (chkAudio && s.enableAudioDetection !== undefined) chkAudio.checked = s.enableAudioDetection;
    }
  } catch (err) {
    console.error("Load models/settings error:", err);
  }
}

async function handleSaveSettings(e) {
  e.preventDefault();
  const body = {
    suspiciousThreshold: parseFloat(document.getElementById('inpSusThresh').value),
    faceConfidenceThreshold: parseFloat(document.getElementById('inpFaceThresh').value),
    enableBehaviorDetection: document.getElementById('chkBehavior').checked,
    enableMaskDetection: document.getElementById('chkMask').checked,
    enableAudioDetection: document.getElementById('chkAudio').checked,
  };
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-CSRFToken': getCsrfToken()
      },
      body: JSON.stringify(body)
    });
    if (res.ok) {
      alert("Detection settings saved to Django database & synced with AI service!");
    } else {
      alert("Failed to save settings.");
    }
  } catch (err) {
    alert("Error saving settings: " + err.message);
  }
}
