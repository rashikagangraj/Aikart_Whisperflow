// aiKart Extension Popup Logic
let ws = null;
let audioContext = null;
let mediaStream = null;
let scriptProcessor = null;
let isRecording = false;
let startTime = null;
let timerInterval = null;
let fullTranscript = [];

const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const btnToggleRecord = document.getElementById('btnToggleRecord');
const recordLabel = document.getElementById('recordLabel');
const btnAnalyze = document.getElementById('btnAnalyze');
const btnClear = document.getElementById('btnClear');
const transcriptFeed = document.getElementById('transcriptFeed');
const timerText = document.getElementById('timerText');

const tabTranscript = document.getElementById('tabTranscript');
const tabSummary = document.getElementById('tabSummary');
const tabInsights = document.getElementById('tabInsights');
const tabDeadlines = document.getElementById('tabDeadlines');

const sectionTranscript = document.getElementById('sectionTranscript');
const sectionSummary = document.getElementById('sectionSummary');
const sectionInsights = document.getElementById('sectionInsights');
const sectionDeadlines = document.getElementById('sectionDeadlines');

const actionItemsList = document.getElementById('actionItemsList');
const projectsList = document.getElementById('projectsList');
const deadlinesList = document.getElementById('deadlinesList');
const taskCount = document.getElementById('taskCount');

const extSummaryText = document.getElementById('extSummaryText');
const extDecisionsList = document.getElementById('extDecisionsList');
const extNextStepsList = document.getElementById('extNextStepsList');
const btnExtCopyMinutes = document.getElementById('btnExtCopyMinutes');

let currentMinutesMarkdown = "";

// Tab switching
function switchTab(activeTab, activeSection) {
  [tabTranscript, tabSummary, tabInsights, tabDeadlines].forEach(t => t.classList.remove('active'));
  [sectionTranscript, sectionSummary, sectionInsights, sectionDeadlines].forEach(s => s.style.display = 'none');
  activeTab.classList.add('active');
  activeSection.style.display = 'flex';
}

tabTranscript.addEventListener('click', () => switchTab(tabTranscript, sectionTranscript));
tabSummary.addEventListener('click', () => switchTab(tabSummary, sectionSummary));
tabInsights.addEventListener('click', () => switchTab(tabInsights, sectionInsights));
tabDeadlines.addEventListener('click', () => switchTab(tabDeadlines, sectionDeadlines));

// WebSocket Connection
function connectWebSocket() {
  return new Promise((resolve, reject) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      resolve(ws);
      return;
    }

    ws = new WebSocket('ws://localhost:8181/ws?model=tiny.en.pt&temperature=0.0&max_cycles=1');
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
      statusText.textContent = 'Streaming';
      statusDot.className = 'status-dot connected';
      resolve(ws);
    };

    ws.onmessage = (e) => {
      try {
        const msg = JSON.parse(e.data);
        // Direct WebSocket meeting intelligence packets
        if (msg.type === "insights_ready" && msg.data) {
          renderMeetingInsights(msg.data);
          return;
        }

        if (msg.type === "insights_error") {
          console.warn("Insight note:", msg.error);
          return;
        }

        if (msg.type === "transcript_chunk" && msg.text) {
          fullTranscript.push(msg.text);
          renderTranscript(msg.text);
          return;
        }

        const text = msg.data && msg.data.text ? msg.data.text.trim() : '';
        if (!text) return;

        if (!msg.is_partial) {
          fullTranscript.push(text);
          renderTranscript(text);
          // Auto analyze on new sentence
          if (fullTranscript.length % 3 === 0) {
            triggerMeetingAnalysis();
          }
        }
      } catch (err) {
        console.error(err);
      }
    };

    ws.onerror = (err) => {
      statusText.textContent = 'Error';
      statusDot.className = 'status-dot';
      reject(err);
    };

    ws.onclose = () => {
      statusText.textContent = 'Idle';
      statusDot.className = 'status-dot';
      if (isRecording) stopRecording();
    };
  });
}

function renderTranscript(text) {
  if (fullTranscript.length === 1) {
    transcriptFeed.innerHTML = '';
  }
  const p = document.createElement('p');
  p.style.margin = '4px 0';
  p.innerHTML = `<strong>•</strong> ${escapeHtml(text)}`;
  transcriptFeed.appendChild(p);
  transcriptFeed.scrollTop = transcriptFeed.scrollHeight;
}

function escapeHtml(str) {
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function convertFloat32ToInt16PCM(inputBuffer, inputSampleRate) {
  const targetSampleRate = 16000;
  let buffer = inputBuffer;
  if (inputSampleRate !== targetSampleRate) {
    const ratio = inputSampleRate / targetSampleRate;
    const newLength = Math.round(inputBuffer.length / ratio);
    const result = new Float32Array(newLength);
    for (let i = 0; i < newLength; i++) {
      result[i] = inputBuffer[Math.floor(i * ratio)];
    }
    buffer = result;
  }
  const pcm16 = new Int16Array(buffer.length);
  for (let i = 0; i < buffer.length; i++) {
    const s = Math.max(-1, Math.min(1, buffer[i]));
    pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
  }
  return pcm16.buffer;
}

async function startRecording() {
  try {
    await connectWebSocket();

    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true
      }
    });

    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioContext.createMediaStreamSource(mediaStream);
    scriptProcessor = audioContext.createScriptProcessor(1024, 1, 1);
    source.connect(scriptProcessor);
    scriptProcessor.connect(audioContext.destination);

    scriptProcessor.onaudioprocess = (e) => {
      if (!isRecording || ws.readyState !== WebSocket.OPEN) return;
      const inputData = e.inputBuffer.getChannelData(0);
      const pcmData = convertFloat32ToInt16PCM(inputData, audioContext.sampleRate);
      ws.send(pcmData);
    };

    isRecording = true;
    btnToggleRecord.classList.add('recording');
    recordLabel.textContent = 'Stop Recording';

    startTime = Date.now();
    timerInterval = setInterval(() => {
      const sec = Math.floor((Date.now() - startTime) / 1000);
      const m = String(Math.floor(sec / 60)).padStart(2, '0');
      const s = String(sec % 60).padStart(2, '0');
      timerText.textContent = `${m}:${s}`;
    }, 1000);

  } catch (err) {
    alert("Audio capture error: " + err.message);
    stopRecording();
  }
}

function stopRecording() {
  isRecording = false;
  btnToggleRecord.classList.remove('recording');
  recordLabel.textContent = 'Start Live Audio';
  if (timerInterval) clearInterval(timerInterval);
  if (scriptProcessor) {
    scriptProcessor.disconnect();
    scriptProcessor = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach(t => t.stop());
    mediaStream = null;
  }
  if (audioContext && audioContext.state !== 'closed') {
    audioContext.close();
    audioContext = null;
  }
  // Trigger 2: Stop button clicked -> POST /stop-meeting -> fire extract_insights()
  const currentFullText = fullTranscript.join(' ').trim();
  if (currentFullText) {
    fetch('http://localhost:8181/stop-meeting', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ transcript: currentFullText })
    }).then(r => r.json()).then(res => {
      if (res.type === 'insights_ready' && res.data) {
        renderMeetingInsights(res.data);
      }
    }).catch(() => triggerMeetingAnalysis());
  } else {
    triggerMeetingAnalysis();
  }
}

btnToggleRecord.addEventListener('click', () => {
  if (isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
});

btnClear.addEventListener('click', () => {
  fullTranscript = [];
  transcriptFeed.innerHTML = '<p style="color: var(--muted); font-size: 12px; text-align: center; margin-top: 50px;">Click "Start Live Audio" to capture meeting speech.</p>';
  actionItemsList.innerHTML = '<p style="color: var(--muted); font-size: 12px;">No action items detected yet.</p>';
  deadlinesList.innerHTML = '<p style="color: var(--muted); font-size: 12px;">No deadlines detected yet.</p>';
  extSummaryText.textContent = 'Summary will generate automatically when speech concludes.';
  extDecisionsList.innerHTML = '<li>Decisions will appear here.</li>';
  extNextStepsList.innerHTML = '<li>Next steps will appear here.</li>';
});

// Trigger Meeting Intelligence API
async function triggerMeetingAnalysis() {
  const text = fullTranscript.join(' ');
  if (!text.trim()) return;

  try {
    const res = await fetch('http://localhost:8181/analyze/meeting', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text, meeting_title: "aiKart Meeting" })
    });

    if (res.ok) {
      const data = await res.json();
      renderMeetingInsights(data);
    }
  } catch (err) {
    console.warn("Analysis error:", err);
  }
}

btnAnalyze.addEventListener('click', triggerMeetingAnalysis);

function renderMeetingInsights(data) {
  // Calendar alert banner
  const extGcalBanner = document.getElementById('extGcalBanner');
  const extGcalText = document.getElementById('extGcalText');
  const btnExtGcalAction = document.getElementById('btnExtGcalAction');

  if (data.calendar_events && data.calendar_events.length > 0) {
    extGcalBanner.style.display = 'flex';
    extGcalText.textContent = `${data.calendar_events.length} calendar event(s) detected —`;
    btnExtGcalAction.onclick = async () => {
      try {
        const syncRes = await fetch('http://localhost:8181/calendar/sync', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ calendar_events: data.calendar_events, timezone: 'Asia/Kolkata' })
        });
        const syncData = await syncRes.json();
        if (syncData.status === 'success') {
          alert(`✅ Added ${syncData.synced_count} event(s) to Google Calendar!`);
        } else {
          alert(`ℹ️ Google Calendar: ${syncData.message}`);
        }
      } catch (err) {
        alert('Calendar sync error: ' + err.message);
      }
    };
  } else {
    extGcalBanner.style.display = 'none';
  }

  // Executive Summary
  if (data.summary) {
    extSummaryText.textContent = data.summary;
  }
  if (data.key_decisions && data.key_decisions.length > 0) {
    extDecisionsList.innerHTML = '';
    data.key_decisions.forEach(d => {
      const li = document.createElement('li');
      li.textContent = d;
      extDecisionsList.appendChild(li);
    });
  }
  if (data.next_steps && data.next_steps.length > 0) {
    extNextStepsList.innerHTML = '';
    data.next_steps.forEach(s => {
      const li = document.createElement('li');
      li.textContent = s;
      extNextStepsList.appendChild(li);
    });
  }

  // Markdown Minutes
  currentMinutesMarkdown = `
# 📝 aiKart Meeting Minutes
*Date: ${new Date().toLocaleString()}*

## 📌 Executive Summary
${data.summary || 'Meeting coordination session.'}

## 🎯 Key Decisions
${(data.key_decisions || []).map(d => '- ' + d).join('\n')}

## ✅ Action Items
${(data.action_items || []).map(a => `- [ ] **${a.owner}**: ${a.task} ${a.deadline ? '*(Due: ' + a.deadline + ')*' : ''}`).join('\n') || '- None recorded.'}

## 🚀 Projects
${(data.projects || []).map(p => '- ' + p).join('\n') || '- None recorded.'}
  `.trim();

  // Action Items
  if (data.action_items && data.action_items.length > 0) {
    taskCount.textContent = `${data.action_items.length} tasks`;
    actionItemsList.innerHTML = '';
    data.action_items.forEach((item, idx) => {
      const row = document.createElement('div');
      row.className = 'action-item-row';
      row.innerHTML = `
        <input type="checkbox" style="margin-top: 2px;">
        <div style="flex: 1;">
          <div class="action-item-text">${escapeHtml(item.task)}</div>
          <div class="action-item-meta">👤 ${escapeHtml(item.owner || item.assignee || 'Team')} ${item.deadline ? '• ⏰ ' + escapeHtml(item.deadline) : ''}</div>
        </div>
      `;
      actionItemsList.appendChild(row);
    });
  }

  // Projects
  if (data.projects && data.projects.length > 0) {
    projectsList.innerHTML = '';
    data.projects.forEach(p => {
      const span = document.createElement('span');
      span.className = 'project-badge';
      span.textContent = p;
      projectsList.appendChild(span);
    });
  }

  // Deadlines & Reminders
  if (data.reminders && data.reminders.length > 0 || (data.calendar_events && data.calendar_events.length > 0)) {
    deadlinesList.innerHTML = '';

    if (data.calendar_events && data.calendar_events.length > 0) {
      const gcalBtn = document.createElement('button');
      gcalBtn.className = 'btn-primary';
      gcalBtn.style.padding = '5px 10px';
      gcalBtn.style.fontSize = '11px';
      gcalBtn.style.marginBottom = '6px';
      gcalBtn.innerHTML = '📅 Push to Google Calendar';
      gcalBtn.onclick = async () => {
        try {
          const syncRes = await fetch('http://localhost:8181/calendar/sync', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ calendar_events: data.calendar_events, timezone: 'Asia/Kolkata' })
          });
          const syncData = await syncRes.json();
          if (syncData.status === 'success') {
            alert(`✅ Added ${syncData.synced_count} event(s) to Google Calendar!`);
          } else {
            alert(`ℹ️ Google Calendar: ${syncData.message}`);
          }
        } catch (err) {
          alert('Calendar sync error: ' + err.message);
        }
      };
      deadlinesList.appendChild(gcalBtn);
    }

    data.reminders.forEach((r, idx) => {
      const card = document.createElement('div');
      card.className = 'action-item-row';
      card.innerHTML = `
        <div style="flex: 1;">
          <div class="action-item-text">${escapeHtml(r.title || r.text)}</div>
          <div class="action-item-meta">⏰ Due: ${escapeHtml(r.due || r.remind_at)}</div>
        </div>
        <button class="reminder-btn" id="remindBtn-${idx}">🔔 Remind Me</button>
      `;
      deadlinesList.appendChild(card);

      setTimeout(() => {
        const btn = document.getElementById(`remindBtn-${idx}`);
        if (btn) {
          btn.addEventListener('click', () => scheduleReminder(r));
        }
      }, 50);
    });
  }
}

btnExtCopyMinutes.addEventListener('click', () => {
  const text = currentMinutesMarkdown || 'No meeting minutes generated yet.';
  navigator.clipboard.writeText(text).then(() => {
    btnExtCopyMinutes.textContent = '✅ Copied!';
    setTimeout(() => btnExtCopyMinutes.textContent = '📋 Copy Minutes', 1500);
  });
});

function scheduleReminder(reminder) {
  const alarmName = `aikart-reminder-${Date.now()}`;
  if (chrome && chrome.alarms) {
    chrome.alarms.create(alarmName, { delayInMinutes: 1 });
    const reminderDataKey = `reminder-${alarmName}`;
    chrome.storage.local.set({
      [reminderDataKey]: {
        title: reminder.title || reminder.text,
        message: `Due: ${reminder.due || reminder.remind_at}`
      }
    });

    if (chrome.notifications) {
      chrome.notifications.create({
        type: "basic",
        iconUrl: "icons/icon-128.png",
        title: "✅ Reminder Scheduled!",
        message: `aiKart will alert you for: ${reminder.title || reminder.text}`
      });
    }
  } else {
    alert(`Reminder set for: ${reminder.title || reminder.text}`);
  }
}
