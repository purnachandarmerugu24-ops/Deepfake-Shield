const form = document.getElementById('uploadForm');
const bar = document.getElementById('bar');
const progressText = document.getElementById('progressText');
const resultBox = document.getElementById('resultBox');
const statusEl = document.getElementById('status');
const scoreEl = document.getElementById('score');
const modeEl = document.getElementById('mode');
let scoreChart, audioChart, videoChart;
const fileInput = document.getElementById('fileInput');

function detectType(name) {
  const n = name.toLowerCase();
  if (n.endsWith('.wav') || n.endsWith('.mp3') || n.endsWith('.ogg') || n.endsWith('.m4a') || n.endsWith('.aac') || n.endsWith('.flac') || n.endsWith('.webm')) return 'audio';
  if (n.endsWith('.mp4') || n.endsWith('.avi') || n.endsWith('.mov') || n.endsWith('.mkv') || n.endsWith('.webm')) return 'video';
  return 'unknown';
}

fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  if (!f) return;
  document.getElementById('filename').textContent = f.name;
  const t = detectType(f.name);
  document.getElementById('type').textContent = t;
  document.getElementById('summary').textContent = t === 'audio'
    ? 'Audio file selected. Ready to analyze.'
    : t === 'video'
    ? 'Video file selected. Ready to analyze.'
    : 'Unsupported type. Upload audio/video.';
});

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const data = new FormData();
  data.append('file', fileInput.files[0]);
  bar.style.width = '0%';
  progressText.textContent = 'Uploading...';
  const res = await fetch('/api/upload', { method: 'POST', body: data });
  const json = await res.json();
  if (!json.id) {
    progressText.textContent = 'Upload failed';
    return;
  }
  document.getElementById('filename').textContent = json.filename || fileInput.files[0]?.name || '-';
  document.getElementById('type').textContent = detectType(json.filename || '');
  document.getElementById('summary').textContent = 'Analyzing… streaming partial scores.';
  progressText.textContent = 'Analyzing...';
  const es = new EventSource(`/api/stream/${json.id}`);
  let finalScore = null;
  let mode = '-';
  const ring = document.getElementById('ringProg');
  const circumference = 2 * Math.PI * 54;
  initCharts();
  es.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    mode = msg.mode || mode;
    if (msg.progress !== undefined) {
      bar.style.width = `${msg.progress}%`;
      progressText.textContent = `Progress: ${msg.progress}%`;
      if (ring) {
        const off = Math.max(circumference - (circumference * msg.progress / 100), 0);
        ring.style.strokeDashoffset = `${off}`;
      }
    }
    if (msg.partial_score !== undefined) {
      scoreEl.textContent = Math.round(msg.partial_score * 100);
      modeEl.textContent = mode;
      pushScore(msg.partial_score);
    }
    if (msg.final_score !== undefined) {
      finalScore = msg.final_score;
      scoreEl.textContent = Math.round(finalScore * 100);
      modeEl.textContent = mode;
      const pct = Math.round(finalScore * 100);
      let status = 'GENUINE';
      if (pct > 70) status = 'FAKE DETECTED';
      else if (pct > 40) status = 'SUSPICIOUS';
      statusEl.textContent = status;
      statusEl.classList.remove('low','medium','high');
      if (pct > 70) statusEl.classList.add('high','chip');
      else if (pct > 40) statusEl.classList.add('medium','chip');
      else statusEl.classList.add('low','chip');
      es.close();
      fetch(`/api/report/${json.id}`)
        .then(r => r.json())
        .then(rep => {
          document.getElementById('filename').textContent = rep.filename || '-';
          document.getElementById('type').textContent = rep.type || '-';
          document.getElementById('summary').textContent = rep.summary || '-';
          const sLink = document.getElementById('summaryLink');
          if (sLink) {
            sLink.href = `/summary/${json.id}`;
            sLink.style.display = 'inline';
          }
          if (rep.type === 'audio') {
            document.getElementById('duration').textContent = (rep.stats?.duration ?? '-');
            document.getElementById('mfcc').textContent = (rep.stats?.mfcc_mean ?? '-');
            document.getElementById('letters').textContent = rep.letters_count ?? '-';
            document.getElementById('transcript').textContent = rep.transcript ?? 'Transcript not available';
            pushAudio(rep.stats);
          } else if (rep.type === 'video') {
            document.getElementById('frames').textContent = rep.stats?.frames ?? '-';
            document.getElementById('blur').textContent = rep.stats?.blur_mean ?? '-';
            document.getElementById('faces').textContent = rep.stats?.faces_total ?? '-';
            document.getElementById('face_ratio').textContent = rep.stats?.faces_frame_ratio ?? '-';
            pushVideo(rep.stats);
          }
        });
    }
  };
  es.onerror = () => {
    progressText.textContent = 'Stream error';
    es.close();
  };
});

function initCharts() {
  const sctx = document.getElementById('scoreChart').getContext('2d');
  scoreChart = new Chart(sctx, {
    type: 'line',
    data: { labels: [], datasets: [{ label: 'Score', data: [], borderColor: '#00fff0', tension: 0.2 }] },
    options: { responsive: true, animation: false, scales: { y: { min: 0, max: 1 } } }
  });
  const actx = document.getElementById('audioChart').getContext('2d');
  audioChart = new Chart(actx, {
    type: 'bar',
    data: { labels: ['MFCC','ZCR','Centroid','Rolloff','Chroma Var'], datasets: [{ label: 'Audio Features', data: [0,0,0,0,0], backgroundColor: '#00b3b3' }] },
    options: { responsive: true, animation: false }
  });
  const vctx = document.getElementById('videoChart').getContext('2d');
  videoChart = new Chart(vctx, {
    type: 'bar',
    data: { labels: ['Frames','Blur','HF','Color','Faces','Face Ratio'], datasets: [{ label: 'Video Features', data: [0,0,0,0,0,0], backgroundColor: '#ff4444' }] },
    options: { responsive: true, animation: false }
  });
}
function pushScore(s) {
  if (!scoreChart) return;
  scoreChart.data.labels.push('');
  scoreChart.data.datasets[0].data.push(s);
  if (scoreChart.data.labels.length > 200) {
    scoreChart.data.labels.shift();
    scoreChart.data.datasets[0].data.shift();
  }
  scoreChart.update('none');
}
function pushAudio(stats) {
  if (!audioChart) return;
  audioChart.data.datasets[0].data = [
    stats?.mfcc_mean ?? 0,
    stats?.zcr_mean ?? 0,
    stats?.centroid_mean ?? 0,
    stats?.rolloff_mean ?? 0,
    stats?.chroma_var ?? 0
  ];
  audioChart.update();
}
function pushVideo(stats) {
  if (!videoChart) return;
  videoChart.data.datasets[0].data = [
    stats?.frames ?? 0,
    stats?.blur_mean ?? 0,
    stats?.hf_mean ?? 0,
    stats?.color_diff_mean ?? 0,
    stats?.faces_total ?? 0,
    stats?.faces_frame_ratio ?? 0
  ];
  videoChart.update();
}
