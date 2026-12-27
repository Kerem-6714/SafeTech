import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const state = {
  webAudioEnabled: false,
  audioCtx: null,
  webNoteTimer: null,
  htmlAudioPlayer: null,
  lastPcAlertTs: 0,
  lastPcAlertTarget: null,
  autoFailover: false,
  autoRecord: false,
  roiDrawingMode: false,
  roiDragStart: null,
  targetRollDeg: 0,
  targetPitchDeg: 0,
  complianceHistory: new Array(45).fill(100),
  fpsHistory: new Array(45).fill(0),
  lastGallerySig: 'init',
  camRotation: 180,
  lastStreamEpoch: null,
  lastActiveSource: '',
  toastTimer: null,
  enforcedRules: { hardhat: true, vest: true, mask: true },
  violationSounds: {},
};

async function apiPost(url, body = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return res.json();
}

function showToast(msg) {
  const el = document.getElementById('eventToast');
  if (!el || !msg) return;
  el.textContent = msg;
  el.classList.remove('hidden');
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.add('hidden'), 3200);
}

function refreshLiveStreamImg() {
  const img = document.getElementById('liveStream');
  if (!img) return;
  img.src = `/api/stream.mjpg?e=${state.lastStreamEpoch || 0}&t=${Date.now()}`;
}

// ---------------- PC HOPARLOR SES MOTORU (Yuksek Kaliteli Ozel Ses & Akustik Uyari) ----------------
function ensureAudioCtx() {
  if (!state.audioCtx) {
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
  return state.audioCtx;
}

function stopPcAudio() {
  if (state.webNoteTimer) {
    clearTimeout(state.webNoteTimer);
    state.webNoteTimer = null;
  }
  if (state.htmlAudioPlayer) {
    try {
      state.htmlAudioPlayer.pause();
      state.htmlAudioPlayer.currentTime = 0;
    } catch (_) {}
  }
}

function playPcTone(freq, durSec = 0.1, waveType = 'triangle') {
  if (!state.webAudioEnabled || freq <= 0) return;
  try {
    const ctx = ensureAudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = waveType;
    osc.frequency.setValueAtTime(freq, ctx.currentTime);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + durSec);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + durSec);
  } catch (_) {}
}

function playPcPreview(previewObj, forceEvenIfMuted = false) {
  stopPcAudio();
  if (!state.webAudioEnabled && !forceEvenIfMuted) return;
  if (!previewObj) return;

  // Kullanici ozel .mp3 / .wav yuklediyse PC hoparlorunden ORIJINAL yuksek kalitesinde cal!
  if (previewObj.audio_url) {
    try {
      state.htmlAudioPlayer = new Audio(previewObj.audio_url);
      state.htmlAudioPlayer.volume = 0.8;
      state.htmlAudioPlayer.play().catch(() => {});
      return;
    } catch (_) {}
  }

  const notes = previewObj.notes || [];
  let idx = 0;
  function step() {
    if (idx >= notes.length) return;
    const [f, d] = notes[idx++];
    if (f > 0) {
      if (!state.audioCtx) ensureAudioCtx();
      const ctx = state.audioCtx;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(f, ctx.currentTime);
      gain.gain.setValueAtTime(0.09, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + Math.max(0.02, (d - 14) / 1000));
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + Math.max(0.02, (d - 14) / 1000));
    }
    state.webNoteTimer = setTimeout(step, d);
  }
  step();
}

// ---------------- THREE.JS 3B DIJITAL IKIZ ----------------
let twinMeshGroup = null;
let twinMaterial = null;
let twinRingMat = null;

function initDigitalTwin() {
  const container = document.getElementById('threeContainer');
  if (!container) return;

  const w = container.clientWidth || 340;
  const h = container.clientHeight || 185;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 100);
  camera.position.set(0, 1.35, 3.3);
  camera.lookAt(0, 0.05, 0);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.innerHTML = '';
  container.appendChild(renderer.domElement);

  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const dir1 = new THREE.DirectionalLight(0x22d3ee, 1.6);
  dir1.position.set(3, 5, 4);
  scene.add(dir1);
  const dir2 = new THREE.DirectionalLight(0x10b981, 1.1);
  dir2.position.set(-3, -2, -2);
  scene.add(dir2);

  const ringGeo = new THREE.RingGeometry(1.02, 1.12, 48);
  twinRingMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.55,
  });
  const ring = new THREE.Mesh(ringGeo, twinRingMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = -0.68;
  scene.add(ring);

  const grid = new THREE.GridHelper(2.6, 10, 0x22d3ee, 0x162436);
  grid.position.y = -0.7;
  scene.add(grid);

  twinMeshGroup = new THREE.Group();
  scene.add(twinMeshGroup);

  twinMaterial = new THREE.MeshStandardMaterial({
    color: 0x22d3ee,
    roughness: 0.28,
    metalness: 0.55,
  });

  const loader = new GLTFLoader();
  loader.load(
    '/assets/white_mesh.glb',
    (gltf) => {
      const root = gltf.scene;
      const box = new THREE.Box3().setFromObject(root);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z, 0.001);
      const scale = 1.45 / maxDim;
      root.scale.setScalar(scale);
      root.position.sub(center.multiplyScalar(scale));
      root.traverse((child) => {
        if (child.isMesh) child.material = twinMaterial;
      });
      twinMeshGroup.add(root);
    },
    undefined,
    () => {
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.75, 28, 18, 0, Math.PI * 2, 0, Math.PI * 0.55),
        twinMaterial
      );
      dome.position.y = -0.2;
      twinMeshGroup.add(dome);
    }
  );

  let spinYaw = 0;
  function animate() {
    requestAnimationFrame(animate);
    spinYaw += 0.005;
    if (twinMeshGroup) {
      const targetZ = THREE.MathUtils.degToRad(-state.targetRollDeg);
      const targetX = THREE.MathUtils.degToRad(state.targetPitchDeg);
      twinMeshGroup.rotation.z += (targetZ - twinMeshGroup.rotation.z) * 0.16;
      twinMeshGroup.rotation.x += (targetX - twinMeshGroup.rotation.x) * 0.16;
      twinMeshGroup.rotation.y = spinYaw;
    }
    ring.rotation.z -= 0.008;
    renderer.render(scene, camera);
  }
  animate();

  window.addEventListener('resize', () => {
    const nw = container.clientWidth || 340;
    const nh = container.clientHeight || 185;
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  });
}

function updateTwinStatusColor(status, shockAlert) {
  if (!twinMaterial || !twinRingMat) return;
  let hex = 0x22d3ee;
  if (shockAlert || status === 'DANGER') hex = 0xef4444;
  else if (status === 'SAFE') hex = 0x10b981;
  else if (status === 'WARNING') hex = 0xf59e0b;
  twinMaterial.color.setHex(hex);
  twinRingMat.color.setHex(hex);
}

// ---------------- SPARKLINE ----------------
function drawSparkline() {
  const canvas = document.getElementById('telemetryChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.beginPath();
  ctx.moveTo(0, h * 0.5);
  ctx.lineTo(w, h * 0.5);
  ctx.stroke();

  const comp = state.complianceHistory;
  ctx.strokeStyle = '#10b981';
  ctx.lineWidth = 2;
  ctx.beginPath();
  comp.forEach((v, i) => {
    const x = (i / (comp.length - 1)) * w;
    const y = h - 5 - (v / 100) * (h - 10);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const fps = state.fpsHistory;
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  fps.forEach((v, i) => {
    const x = (i / (fps.length - 1)) * w;
    const norm = Math.min(1, v / 30);
    const y = h - 5 - norm * (h - 10);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

// ---------------- ROI CIZIM ----------------
function initRoiCanvas() {
  const canvas = document.getElementById('roiCanvas');
  const btn = document.getElementById('btnToggleRoi');
  const hint = document.getElementById('roiHint');
  if (!canvas || !btn) return;

  btn.addEventListener('click', async () => {
    state.roiDrawingMode = !state.roiDrawingMode;
    btn.classList.toggle('active', state.roiDrawingMode);
    canvas.classList.toggle('drawing-mode', state.roiDrawingMode);
    hint.classList.toggle('hidden', !state.roiDrawingMode);
    if (!state.roiDrawingMode) {
      await apiPost('/api/vision/config', { roi_enabled: false });
    }
  });

  canvas.addEventListener('mousedown', (e) => {
    if (!state.roiDrawingMode) return;
    const rect = canvas.getBoundingClientRect();
    state.roiDragStart = {
      x: (e.clientX - rect.left) / rect.width,
      y: (e.clientY - rect.top) / rect.height,
    };
  });

  canvas.addEventListener('mousemove', (e) => {
    if (!state.roiDrawingMode || !state.roiDragStart) return;
    const rect = canvas.getBoundingClientRect();
    const curX = (e.clientX - rect.left) / rect.width;
    const curY = (e.clientY - rect.top) / rect.height;

    canvas.width = rect.width;
    canvas.height = rect.height;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const x1 = Math.min(state.roiDragStart.x, curX) * canvas.width;
    const y1 = Math.min(state.roiDragStart.y, curY) * canvas.height;
    const rw = Math.abs(curX - state.roiDragStart.x) * canvas.width;
    const rh = Math.abs(curY - state.roiDragStart.y) * canvas.height;

    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x1, y1, rw, rh);
    ctx.fillStyle = 'rgba(34, 211, 238, 0.14)';
    ctx.fillRect(x1, y1, rw, rh);
  });

  window.addEventListener('mouseup', async (e) => {
    if (!state.roiDrawingMode || !state.roiDragStart) return;
    const rect = canvas.getBoundingClientRect();
    const curX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const curY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const x1 = Math.min(state.roiDragStart.x, curX);
    const y1 = Math.min(state.roiDragStart.y, curY);
    const x2 = Math.max(state.roiDragStart.x, curX);
    const y2 = Math.max(state.roiDragStart.y, curY);
    state.roiDragStart = null;

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (x2 - x1 > 0.12 && y2 - y1 > 0.12) {
      await apiPost('/api/vision/config', {
        roi_enabled: true,
        roi_norm: [x1, y1, x2, y2],
      });
      hint.classList.add('hidden');
      canvas.classList.remove('drawing-mode');
    }
  });
}

// ---------------- UI KONTROLLERI ----------------
function bindControls() {
  // Kaynak secimi
  document.querySelectorAll('[data-source]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const mode = btn.dataset.source;
      document.querySelectorAll('[data-source]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      await apiPost('/api/source', { mode });
      setTimeout(refreshLiveStreamImg, 120);
    });
  });

  document.getElementById('btnReconnect').addEventListener('click', async () => {
    showToast('🔄 Kamera bağlantısı ve yayın yenileniyor...');
    await apiPost('/api/reconnect', {});
    setTimeout(refreshLiveStreamImg, 180);
  });

  const btnFailover = document.getElementById('btnAutoFailover');
  btnFailover.addEventListener('click', async () => {
    state.autoFailover = !state.autoFailover;
    btnFailover.classList.toggle('active', state.autoFailover);
    await apiPost('/api/source', { mode: 'deneyap', auto_failover: state.autoFailover });
    showToast(
      state.autoFailover
        ? '⚡ Oto-Yedek Aktif: Kart çekilirse PC Webcam açılır, takılınca anında Deneyap\'a döner'
        : '⚡ Oto-Yedek Kapatıldı'
    );
  });

  document.getElementById('liveStream').addEventListener('error', () => {
    setTimeout(refreshLiveStreamImg, 600);
  });

  // Otomatik Goruntu Kaydetme Ac / Kapat Salteri
  const btnAutoRec = document.getElementById('btnAutoRecord');
  btnAutoRec.addEventListener('click', async () => {
    state.autoRecord = !state.autoRecord;
    await apiPost('/api/auto-record', { enabled: state.autoRecord });
    syncAutoRecordUi(state.autoRecord);
    showToast(
      state.autoRecord
        ? '🟢 Otomatik İhlal Fotoğraf Kaydı Açıldı'
        : '⚪ Otomatik Fotoğraf Kaydı Kapatıldı (Yalnızca manuel çekim yapılır)'
    );
  });

  // Sayaclari sifirla & Galeriyi temizle
  document.getElementById('btnResetStats').addEventListener('click', async () => {
    await apiPost('/api/stats/reset');
    showToast('🔄 Tüm KKD ihlal sayaçları sıfırlandı');
  });

  document.getElementById('btnClearGallery').addEventListener('click', async () => {
    await apiPost('/api/incidents/clear');
    state.lastGallerySig = '';
    renderGallery([]);
    showToast('🗑️ Kayıt galerisi temizlendi');
  });

  // ---------------- SECILEBILIR KKD KURALLARI (BARET / YELEK / MASKE) ----------------
  const ruleMap = [
    ['ruleHardhat', 'hardhat', 'Baret Denetimi'],
    ['ruleVest', 'vest', 'İkaz Yeleği Denetimi'],
    ['ruleMask', 'mask', 'Maske Denetimi'],
  ];
  ruleMap.forEach(([domId, key, label]) => {
    document.getElementById(domId).addEventListener('change', async (e) => {
      state.enforcedRules[key] = e.target.checked;
      document.getElementById(`ppeRow_${key}`).classList.toggle('disabled', !e.target.checked);
      await apiPost('/api/vision/config', { enforced_rules: state.enforcedRules });
      showToast(`${e.target.checked ? '✅ Aktif:' : '⚪ Devre Dışı:'} ${label}`);
    });
  });

  // ---------------- IHLALE OZEL SES ATAMA, TEST VE DOSYA YUKLEME ----------------
  document.querySelectorAll('.snd-select').forEach((sel) => {
    sel.addEventListener('change', async () => {
      const vtype = sel.dataset.vtype;
      await apiPost('/api/sound/assign', {
        violation_type: vtype,
        profile_id: sel.value,
      });
      showToast('🔊 İhlal ses profili güncellendi');
    });
  });

  document.querySelectorAll('.btn-snd-test').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const vtype = btn.dataset.vtype;
      const res = await apiPost('/api/sound/test', { violation_type: vtype });
      if (res.ok && res.preview) {
        playPcPreview(res.preview, state.webAudioEnabled);
      }
    });
  });

  document.querySelectorAll('.snd-file-input').forEach((inp) => {
    inp.addEventListener('change', async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const vtype = inp.dataset.vtype;
      const namesTr = { hardhat: 'Baret', vest: 'Yelek', mask: 'Maske' };
      showToast(`🔊 "${file.name}" ${namesTr[vtype]} ihlal sesi olarak işleniyor...`);

      const fd = new FormData();
      fd.append('violation_type', vtype);
      fd.append('file', file);
      try {
        const resp = await fetch('/api/sound/upload', { method: 'POST', body: fd });
        const data = await resp.json();
        if (resp.ok && data.ok) {
          ensureCustomOptionInSelect(vtype, data.custom_name);
          showToast(`✅ ${namesTr[vtype]} İhlal Sesi Atandı: ${data.custom_name}`);
          if (data.preview) playPcPreview(data.preview, state.webAudioEnabled);
        } else {
          showToast(`⚠️ Ses hatası: ${data.detail || 'Dosya okunamadı'}`);
        }
      } catch (err) {
        showToast(`⚠️ Yükleme hatası: ${err}`);
      }
      e.target.value = '';
    });
  });

  // ---------------- D13 KAPI SERVOSU ----------------
  document.querySelectorAll('[data-gmode]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const r = await apiPost('/api/gate/mode', { mode: btn.dataset.gmode });
      if (r.gate) applyGate(r.gate);
    });
  });
  const angleSlider = document.getElementById('gateAngleSlider');
  angleSlider.addEventListener('input', () => {
    document.getElementById('gateAngleLbl').textContent = `${angleSlider.value}°`;
  });
  angleSlider.addEventListener('change', async () => {
    await apiPost('/api/gate/config', { open_angle: Number(angleSlider.value) });
    angleSlider.blur();
  });
  const holdSlider = document.getElementById('gateHoldSlider');
  holdSlider.addEventListener('input', () => {
    document.getElementById('gateHoldLbl').textContent = `${holdSlider.value} sn`;
  });
  holdSlider.addEventListener('change', async () => {
    await apiPost('/api/gate/config', { hold_sec: Number(holdSlider.value) });
    holdSlider.blur();
  });

  // Buzzer Donanim Tipi (Pasif PWM vs Aktif DC)
  const btnPass = document.getElementById('btnHwPassive');
  const btnAct = document.getElementById('btnHwActive');
  btnPass.addEventListener('click', async () => {
    btnPass.classList.add('active');
    btnAct.classList.remove('active');
    await apiPost('/api/sound/buzzer-hw', { active_dc: false });
    showToast('🔊 Donanım: Pasif Piezo Buzzer (PWM Frekans Modu)');
  });
  btnAct.addEventListener('click', async () => {
    btnAct.classList.add('active');
    btnPass.classList.remove('active');
    await apiPost('/api/sound/buzzer-hw', { active_dc: true });
    showToast('🔊 Donanım: Aktif Buzzer (Cızırtısız Net DC Darbe Modu)');
  });

  document.getElementById('btnStopSound').addEventListener('click', async () => {
    stopPcAudio();
    await apiPost('/api/sound/stop');
  });

  document.getElementById('btnMute15s').addEventListener('click', async () => {
    stopPcAudio();
    await apiPost('/api/sound/mute');
    showToast('🔕 Alarm 15 saniye boyunca susturuldu');
  });

  // PC Hoparlor toggle
  const btnAudio = document.getElementById('btnWebAudio');
  btnAudio.addEventListener('click', () => {
    state.webAudioEnabled = !state.webAudioEnabled;
    btnAudio.classList.toggle('active', state.webAudioEnabled);
    document.getElementById('webAudioLabel').textContent = state.webAudioEnabled ? 'PC Ses Açık' : 'PC Ses Kapalı';
    if (state.webAudioEnabled) playPcTone(1047, 0.08);
    else stopPcAudio();
  });

  // Filtreler
  document.querySelectorAll('[data-filter]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('[data-filter]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      await apiPost('/api/vision/config', { visual_filter: btn.dataset.filter });
    });
  });

  // AI Motoru
  document.querySelectorAll('[data-engine]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('[data-engine]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const mode = btn.dataset.engine;
      const names = {
        safetech_pro: 'YOLO11n KKD',
        fewshot_only: 'Canlı Kalibrasyon',
        repo_tflite: 'Repo TFLite',
      };
      document.getElementById('activeEngineTag').textContent = names[mode] || mode;
      await apiPost('/api/vision/config', { ai_mode: mode });
    });
  });

  const confSlider = document.getElementById('confSlider');
  confSlider.addEventListener('input', () => {
    document.getElementById('thresLabel').textContent = `%${confSlider.value}`;
  });
  confSlider.addEventListener('change', async () => {
    await apiPost('/api/vision/config', { conf_threshold: Number(confSlider.value) / 100 });
  });

  // Few-Shot
  document.getElementById('btnFsSafe').addEventListener('click', async () => {
    const r = await apiPost('/api/fewshot/sample', { label: 'safe' });
    if (r.counts) updateFewShotCounts(r.counts);
  });
  document.getElementById('btnFsDanger').addEventListener('click', async () => {
    const r = await apiPost('/api/fewshot/sample', { label: 'danger' });
    if (r.counts) updateFewShotCounts(r.counts);
  });
  document.getElementById('btnFsClear').addEventListener('click', async () => {
    const r = await apiPost('/api/fewshot/clear');
    if (r.counts) updateFewShotCounts(r.counts);
  });

  // OV2640 Kontrolleri
  document.getElementById('camResSelect').addEventListener('change', (e) => {
    apiPost('/api/camera', { resolution: e.target.value });
  });
  const brSlider = document.getElementById('camBrSlider');
  brSlider.addEventListener('input', () => {
    document.getElementById('brVal').textContent = brSlider.value;
  });
  brSlider.addEventListener('change', () => {
    apiPost('/api/camera', { brightness: Number(brSlider.value) });
  });
  document.getElementById('chkMirror').addEventListener('change', (e) => {
    apiPost('/api/camera', { hmirror: e.target.checked });
  });
  document.getElementById('chkFlip').addEventListener('change', (e) => {
    apiPost('/api/camera', { vflip: e.target.checked });
  });
  document.getElementById('chkClahe').addEventListener('change', (e) => {
    apiPost('/api/vision/config', { auto_clahe: e.target.checked });
  });

  document.getElementById('btnSnapshot').addEventListener('click', async () => {
    await apiPost('/api/snapshot');
    showToast('📸 Anlık görüntü galeriye kaydedildi');
  });

  document.getElementById('btnRotateCam').addEventListener('click', async () => {
    state.camRotation = (state.camRotation + 90) % 360;
    document.getElementById('rotLabel').textContent = `${state.camRotation}°`;
    await apiPost('/api/camera', { rotation: state.camRotation });
  });

  document.getElementById('fileTestInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/test-image', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.ok) {
      openModal(
        `Görsel KKD Analizi — ${data.vision.headline_tr}`,
        `<img src="${data.annotated_image}" alt="Analiz Sonucu" />
         <div class="diag-box">
           <strong>Durum:</strong> ${data.vision.headline_tr}<br/>
           <strong>Seçili Kurallara Uyum:</strong> %${data.vision.compliance_score} &nbsp;|&nbsp;
           <strong>Baret Eksik:</strong> ${data.vision.hardhat_missing} &nbsp;|&nbsp;
           <strong>Yelek Eksik:</strong> ${data.vision.vest_missing} &nbsp;|&nbsp;
           <strong>Maske Eksik:</strong> ${data.vision.mask_missing}
         </div>`
      );
    }
    e.target.value = '';
  });

  document.getElementById('btnShowDiagnostic').addEventListener('click', () => {
    openModal(
      'SafeTech Repo (baret_model.tflite) Teknik Analiz ve Yapılan Düzeltmeler',
      `<div class="diag-box">
         <strong>1. Çift Normalizasyon (/255.0) Hatası Giderildi:</strong><br/>
         Modelin ilk katmanında gömülü <code>layers.Rescaling(1./255)</code> bulunduğu için harici kodda yapılan ikinci bölme işlemi kaldırıldı.
       </div>
       <div class="diag-box">
         <strong>2. Çoklu KKD Nesne Tespit Motoru:</strong><br/>
         Orijinal sınıflandırıcının yanında, Baret, İkaz Yeleği, Maske ve Personel konumlarını ayrı ayrı denetleyen yerel <strong>YOLO11n KKD ONNX</strong> motoru aktif olarak çalışmaktadır.
       </div>`
    );
  });

  document.getElementById('btnCloseModal').addEventListener('click', closeModal);
  document.getElementById('modalBackdrop').addEventListener('click', (e) => {
    if (e.target.id === 'modalBackdrop') closeModal();
  });
}

function ensureCustomOptionInSelect(vtype, customName) {
  const sel = document.getElementById(`sndSelect_${vtype}`);
  if (!sel) return;
  let opt = sel.querySelector('option[value="custom"]');
  if (!opt) {
    opt = document.createElement('option');
    opt.value = 'custom';
    sel.prepend(opt);
  }
  opt.textContent = `🎵 Özel: ${customName}`;
  sel.value = 'custom';
}

function syncAutoRecordUi(enabled) {
  state.autoRecord = Boolean(enabled);
  const btn = document.getElementById('btnAutoRecord');
  const lbl = document.getElementById('autoRecLabel');
  if (btn && lbl) {
    btn.classList.toggle('rec-on', state.autoRecord);
    lbl.textContent = state.autoRecord ? 'Açık' : 'Kapalı';
  }
}

function updateFewShotCounts(counts) {
  document.getElementById('cntFsSafe').textContent = counts.safe ?? 0;
  document.getElementById('cntFsDanger').textContent = counts.danger ?? 0;
}

function openModal(title, html) {
  document.getElementById('modalTitle').textContent = title;
  document.getElementById('modalBody').innerHTML = html;
  document.getElementById('modalBackdrop').classList.remove('hidden');
}

function closeModal() {
  document.getElementById('modalBackdrop').classList.add('hidden');
}

function applyGate(g) {
  document.getElementById('gateCard').classList.toggle('gate-open', g.open);
  document.getElementById('gateStateText').textContent = g.open ? '🔓 AÇIK' : '🔒 KİLİTLİ';
  document.getElementById('gateReasonText').textContent = g.reason;
  document.getElementById('gateAngleVal').textContent = `${g.angle}°`;
  document.getElementById('gateNeedle').style.transform = `rotate(${-g.angle}deg)`;
  document.getElementById('gateProgressBar').style.width = `${Math.round(g.progress * 100)}%`;
  document.querySelectorAll('[data-gmode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.gmode === g.mode);
  });
  document.querySelectorAll('[data-req]').forEach((c) => {
    const required = g.required.includes(c.dataset.req);
    const missing = g.missing.includes(c.dataset.req);
    c.classList.toggle('req-off', !required);
    c.classList.toggle('req-ok', required && !missing);
    c.classList.toggle('req-miss', required && missing);
  });
  [
    ['gateAngleSlider', 'gateAngleLbl', g.open_angle, '°'],
    ['gateHoldSlider', 'gateHoldLbl', g.hold_sec, ' sn'],
  ].forEach(([sliderId, labelId, val, unit]) => {
    const slider = document.getElementById(sliderId);
    if (document.activeElement === slider) return;
    slider.value = val;
    document.getElementById(labelId).textContent = `${val}${unit}`;
  });
}

// ---------------- CANLI TELEMETRI UYGULAYICI ----------------
function applyTelemetry(data) {
  const b = data.board;
  const v = data.vision;
  const stats = data.session_stats || {};
  const rules = data.config?.enforced_rules || state.enforcedRules;

  if (state.lastStreamEpoch !== null && b.stream_epoch !== state.lastStreamEpoch) {
    state.lastStreamEpoch = b.stream_epoch;
    refreshLiveStreamImg();
    if (b.last_event) showToast(`✅ ${b.last_event}`);
  } else if (state.lastStreamEpoch === null) {
    state.lastStreamEpoch = b.stream_epoch;
  }

  if (b.active_source && b.active_source !== state.lastActiveSource) {
    const prev = state.lastActiveSource;
    state.lastActiveSource = b.active_source;
    if (prev) refreshLiveStreamImg();
  }

  document.querySelectorAll('[data-source]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.source === b.source_mode);
  });
  state.autoFailover = Boolean(b.auto_failover);
  document.getElementById('btnAutoFailover').classList.toggle('active', state.autoFailover);
  syncAutoRecordUi(data.auto_record_enabled);

  const srcNames = {
    deneyap: `DENEYAP (${b.port})`,
    webcam: b.protocol === 'OTO_YEDEK_WEBCAM' ? 'OTO-YEDEK WEBCAM' : 'PC WEBCAM',
    demo: 'SİMÜLASYON',
    waiting: 'USB BEKLENİYOR',
  };
  document.getElementById('activeSourceTag').textContent = srcNames[b.active_source] || b.active_source;

  const connPill = document.getElementById('connPill');
  connPill.classList.toggle('online', b.connected);
  if (b.active_source === 'webcam') {
    document.getElementById('connText').textContent =
      b.protocol === 'OTO_YEDEK_WEBCAM' ? 'YEDEK: PC WEBCAM (DENEYAP ARANIYOR)' : 'BAĞLI: PC WEBCAM';
  } else if (b.active_source === 'demo') {
    document.getElementById('connText').textContent = 'AKTİF: SİMÜLASYON MOTORU';
  } else {
    document.getElementById('connText').textContent = b.connected
      ? `BAĞLI: ${b.port} (${b.protocol})`
      : (b.last_error || 'DENEYAP USB BEKLENİYOR...');
  }

  document.getElementById('hdrFps').textContent = `${b.fps.toFixed(1)} FPS`;
  document.getElementById('hdrKbps').textContent = `${Math.round(b.kbps)} kbps`;
  document.getElementById('hdrLatency').textContent = `${v.inference_ms.toFixed(1)} ms`;
  document.getElementById('hdrTemp').textContent = b.imu_ready ? `${b.temp_c.toFixed(1)} °C` : '-- °C';
  document.getElementById('hdrPsram').textContent = b.psram_active ? `${Math.round(b.free_psram_kb)} KB` : 'DRAM';
  document.getElementById('resTag').textContent = b.frame_width ? `${b.frame_width}×${b.frame_height}` : '--';
  document.getElementById('aiFpsTag').textContent = `AI: ${(data.ai_fps || 0).toFixed(1)} FPS`;

  // Karar Banneri
  const banner = document.getElementById('verdictBanner');
  banner.className = `verdict-banner status-${(v.status || 'IDLE').toLowerCase()}`;
  const badgeMap = { SAFE: 'GÜVENLİ', DANGER: 'KRİTİK İHLAL', WARNING: 'KKD EKSİK', IDLE: 'İZLEMEDE' };
  document.getElementById('verdictBadge').textContent = badgeMap[v.status] || v.status;
  document.getElementById('verdictHeadline').textContent = v.headline_tr;
  document.getElementById('videoCard').classList.toggle('danger-glow', v.status === 'DANGER');
  document.getElementById('muteTag').classList.toggle('hidden', !b.muted_by_button);

  const lensAlert = document.getElementById('lensAlert');
  lensAlert.classList.toggle('hidden', !(b.connected && b.active_source === 'deneyap' && v.lens_covered));
  document.getElementById('lumaVal').textContent = v.mean_luma;

  // IMU & 3B Ikiz
  state.targetRollDeg = b.roll_deg || 0;
  state.targetPitchDeg = b.pitch_deg || 0;
  document.getElementById('valPitch').textContent = `${(b.pitch_deg || 0).toFixed(1)}°`;
  document.getElementById('valRoll').textContent = `${(b.roll_deg || 0).toFixed(1)}°`;
  document.getElementById('valVib').textContent = `${(b.vibration_g || 0).toFixed(2)}g`;
  document.getElementById('imuStatusPill').textContent = b.imu_ready ? 'LSM6DSM AKTİF' : 'BEKLEMEDE';
  document.getElementById('shockToast').classList.toggle('hidden', !b.shock_alert);
  document.getElementById('shockGVal').textContent = (b.vibration_g || 0).toFixed(2);
  updateTwinStatusColor(v.status, b.shock_alert);

  // ---------------- KKD SAYAC MATRISI GUNCELLEMESI ----------------
  document.getElementById('cntPerson').textContent = v.persons_count ?? 0;

  state.enforcedRules = rules;
  document.getElementById('ruleHardhat').checked = Boolean(rules.hardhat);
  document.getElementById('ruleVest').checked = Boolean(rules.vest);
  document.getElementById('ruleMask').checked = Boolean(rules.mask);

  const activeViols = v.active_violations || [];
  ['hardhat', 'vest', 'mask'].forEach((k) => {
    const row = document.getElementById(`ppeRow_${k}`);
    if (row) {
      row.classList.toggle('disabled', !rules[k]);
      row.classList.toggle('violating', rules[k] && activeViols.includes(k));
    }
  });

  document.getElementById('liveHardhatOk').textContent = v.hardhat_ok ?? 0;
  document.getElementById('liveHardhatMiss').textContent = v.hardhat_missing ?? 0;
  document.getElementById('totHardhatViol').textContent = stats.hardhat_violations ?? 0;

  document.getElementById('liveVestOk').textContent = v.vest_ok ?? 0;
  document.getElementById('liveVestMiss').textContent = v.vest_missing ?? 0;
  document.getElementById('totVestViol').textContent = stats.vest_violations ?? 0;

  document.getElementById('liveMaskOk').textContent = v.mask_ok ?? 0;
  document.getElementById('liveMaskMiss').textContent = v.mask_missing ?? 0;
  document.getElementById('totMaskViol').textContent = stats.mask_violations ?? 0;

  if (data.gate) applyGate(data.gate);
  document.getElementById('gateOpenCount').textContent = stats.gate_openings ?? 0;

  // Uyumluluk halkasi
  const score = v.compliance_score ?? 100;
  document.getElementById('complianceVal').textContent = `${score}%`;
  const circle = document.getElementById('complianceCircle');
  circle.style.strokeDashoffset = String(264 - (score / 100) * 264);
  circle.style.stroke = score >= 80 ? '#10b981' : (score >= 50 ? '#f59e0b' : '#ef4444');

  // ---------------- IHLALE OZEL SES DURUMU ----------------
  if (data.violation_sounds) {
    state.violationSounds = data.violation_sounds;
    ['hardhat', 'vest', 'mask'].forEach((vt) => {
      const scfg = data.violation_sounds[vt];
      if (!scfg) return;
      if (scfg.has_custom && scfg.custom_name) {
        ensureCustomOptionInSelect(vt, scfg.custom_name);
      }
      const sel = document.getElementById(`sndSelect_${vt}`);
      if (sel && document.activeElement !== sel) {
        sel.value = scfg.profile_id;
      }
      const srow = document.getElementById(`sndRow_${vt}`);
      if (srow) srow.classList.toggle('sounding', data.active_alarm_target === vt && !b.muted_by_button);
    });
  }

  const bBadge = document.getElementById('buzzerStateBadge');
  const alarmNames = { hardhat: 'BARET ALARMI', vest: 'YELEK İKAZI', mask: 'MASKE UYARISI' };
  const target = data.active_alarm_target;
  if (b.muted_by_button) {
    bBadge.textContent = 'D12: SUSTURULDU';
    bBadge.classList.remove('ringing');
  } else if (target) {
    bBadge.textContent = `🔊 ${alarmNames[target] || 'ALARM'}`;
    bBadge.classList.add('ringing');
  } else {
    bBadge.textContent = 'D12: HAZIR';
    bBadge.classList.remove('ringing');
  }

  // PC Ses Acik ise aktif ihlale atanan sesi/dosyayi PC hoparlorunden de cal
  if (state.webAudioEnabled && target && !b.muted_by_button) {
    const now = performance.now();
    if (target !== state.lastPcAlertTarget || (now - state.lastPcAlertTs) > 2400) {
      state.lastPcAlertTarget = target;
      state.lastPcAlertTs = now;
      const scfg = state.violationSounds[target];
      if (scfg && scfg.profile_id !== 'silent') {
        playPcPreview({ audio_url: scfg.profile_id === 'custom' ? scfg.custom_audio_url : '', notes: scfg.notes });
      }
    }
  } else if (!target) {
    state.lastPcAlertTarget = null;
  }

  // Few-Shot & TFLite
  if (v.fewshot_counts) updateFewShotCounts(v.fewshot_counts);
  const fsWrap = document.getElementById('fsMeterWrap');
  if (v.fewshot_active && v.fewshot_prob_safe !== null) {
    fsWrap.classList.remove('hidden');
    const pct = Math.round(v.fewshot_prob_safe * 100);
    document.getElementById('fsProbBar').style.width = `${pct}%`;
    document.getElementById('fsProbBar').style.background = pct >= 52 ? '#10b981' : '#ef4444';
    document.getElementById('fsProbText').textContent = `%${pct}`;
  } else {
    fsWrap.classList.add('hidden');
  }

  document.getElementById('tfMs').textContent = v.tflite_ms.toFixed(2);
  (v.tflite_probs || [0, 0, 0]).forEach((p, idx) => {
    const bar = document.getElementById(`tfBar${idx}`);
    const lbl = document.getElementById(`tfVal${idx}`);
    if (bar && lbl) {
      bar.style.width = `${Math.round(p * 100)}%`;
      lbl.textContent = p.toFixed(2);
    }
  });

  state.complianceHistory.push(score);
  state.complianceHistory.shift();
  state.fpsHistory.push(b.fps || 0);
  state.fpsHistory.shift();
  drawSparkline();

  renderGallery(data.incidents || []);
}

function renderGallery(incidents) {
  const sig = incidents.map((i) => i.id).join(',');
  if (sig === state.lastGallerySig) return;
  state.lastGallerySig = sig;

  document.getElementById('galleryCount').textContent = incidents.length;
  const list = document.getElementById('galleryList');
  if (!incidents.length) {
    list.innerHTML =
      '<div class="empty-gallery">Otomatik kayıt kapalı. "📸 Anlık Çek" veya "⏺ Oto-Kayıt" ile kayıt alabilirsiniz.</div>';
    return;
  }
  list.innerHTML = '';
  incidents.slice(0, 8).forEach((item) => {
    const div = document.createElement('div');
    div.className = 'incident-item';
    div.innerHTML = `
      <img src="${item.image_url}" loading="lazy" alt="${item.title}" />
      <div class="incident-meta">
        <div class="i-time">${item.time} • %${item.compliance_score}</div>
        <div>${item.title.slice(0, 26)}</div>
      </div>
    `;
    div.addEventListener('click', () => {
      openModal(
        `Olay Kaydı (${item.time})`,
        `<img src="${item.image_url}" alt="${item.title}" />
         <div class="diag-box">
           <strong>Başlık:</strong> ${item.title}<br/>
           <strong>Saat:</strong> ${item.time} &nbsp;|&nbsp; <strong>Uyumluluk Skoru:</strong> %${item.compliance_score}
         </div>`
      );
    });
    list.appendChild(div);
  });
}

function connectWebSocket() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (ev) => {
    try {
      applyTelemetry(JSON.parse(ev.data));
    } catch (_) {}
  };
  ws.onclose = () => {
    setTimeout(() => {
      connectWebSocket();
      refreshLiveStreamImg();
    }, 1000);
  };
}

window.addEventListener('DOMContentLoaded', () => {
  initDigitalTwin();
  initRoiCanvas();
  bindControls();
  connectWebSocket();
});
