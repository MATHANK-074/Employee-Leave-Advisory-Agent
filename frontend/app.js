const state = {
  employeeId: localStorage.getItem('leaveEmployee') || 'E1042',
  sessionId: 'ui-' + Math.random().toString(36).slice(2),
  employees: [],
};

const $ = (id) => document.getElementById(id);

const escapeHtml = (s) =>
  String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const dateText = (s) => {
  if (!s) return '—';
  const d = new Date(`${s}T00:00:00`);
  return Number.isNaN(d.getTime()) ? s : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
};

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || data.error || 'Request failed');
  }
  return data;
}

function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  setTimeout(() => el.classList.add('hidden'), 3200);
}

function statusBadge(status) {
  const low = String(status || '').toLowerCase();
  const cls = low.includes('approved') ? 'approved' : low.includes('rejected') || low.includes('cancelled') ? 'rejected' : '';
  return `<span class="status-badge ${cls}">${escapeHtml(status)}</span>`;
}

const VIEW_TITLES = {
  assistant: ['AGENTIC WORKSPACE', 'AI Leave Advisory Assistant'],
  overview: ['EMPLOYEE OVERVIEW', 'Leave Balances & Activity'],
  request: ['LEAVE PLANNER', 'Check Eligibility & Submit'],
  history: ['REQUEST HISTORY', 'My Leave Requests'],
  policy: ['KNOWLEDGE BASE', 'Policy Centre'],
};

function showView(view) {
  document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
  $(`${view}View`).classList.add('active');
  document.querySelectorAll('.nav-item').forEach((n) => n.classList.toggle('active', n.dataset.view === view));
  const [eyebrow, title] = VIEW_TITLES[view] || ['AGENTIC WORKSPACE', 'Leave Advisory'];
  $('viewEyebrow').textContent = eyebrow;
  $('viewTitle').textContent = title;
  if (view === 'history') loadHistory();
  if (view === 'overview') loadOverview();
}

async function loadHealth() {
  try {
    const h = await api('/health');
    $('healthDot').classList.remove('offline');
    $('healthText').textContent = 'Backend operational';
    $('providerText').textContent = h.provider_mode || 'FastAPI + RAG';
  } catch (_) {
    $('healthDot').classList.add('offline');
    $('healthText').textContent = 'Backend unreachable';
    $('providerText').textContent = 'Check FastAPI server';
  }
}

async function loadEmployees() {
  try {
    const data = await api('/api/employees');
    state.employees = data.employees || [];
    if (state.employees.length && !state.employees.some((e) => e.employee_id === state.employeeId)) {
      state.employeeId = state.employees[0].employee_id;
    }
    renderActiveEmployee();
    await loadOverview();
  } catch (e) {
    $('profileName').textContent = 'Unavailable';
    $('profileMeta').textContent = e.message;
    toast(e.message);
  }
}

function renderActiveEmployee() {
  const emp = state.employees.find((e) => e.employee_id === state.employeeId);
  if (!emp) return;
  const initials = emp.employee_name
    .split(' ')
    .map((p) => p[0])
    .join('')
    .slice(0, 2)
    .toUpperCase();
  $('profileAvatar').textContent = initials;
  $('profileName').textContent = emp.employee_name;
  $('profileMeta').textContent = `${emp.employee_id} · ${emp.location}`;
}

function selectEmployee(empId) {
  state.employeeId = empId;
  localStorage.setItem('leaveEmployee', empId);
  state.sessionId = `ui-${empId}-${Date.now()}`;
  $('employeeModal').classList.add('hidden');
  $('chatConfirmBanner').classList.add('hidden');
  renderActiveEmployee();
  loadOverview();
  if ($('historyView').classList.contains('active')) loadHistory();
}

async function loadOverview() {
  if (!state.employeeId) return;
  try {
    const [balRes, reqRes] = await Promise.all([
      api(`/api/leave/balance/${encodeURIComponent(state.employeeId)}`),
      api(`/api/leave/requests/${encodeURIComponent(state.employeeId)}`),
    ]);

    const balances = balRes.balances || {};
    const categories = ['Annual', 'Sick', 'Casual', 'Parental'];

    $('topbarBalances').innerHTML = categories
      .map((cat) => `<div class="qb-pill">${cat}<strong>${balances[cat] ?? 0}d</strong></div>`)
      .join('');

    $('balanceGrid').innerHTML = categories
      .map(
        (cat) =>
          `<div class="balance-card"><span>${cat} Leave</span><strong>${balances[cat] ?? 0}</strong><span>days available</span></div>`
      )
      .join('');

    const recent = (reqRes.requests || []).slice().reverse().slice(0, 4);
    $('overviewRequests').innerHTML = recent.length
      ? recent
          .map(
            (r) =>
              `<div class="request-row">
                <div>
                  <strong>${escapeHtml(r.leave_type)} Leave</strong>
                  <div class="muted">${dateText(r.start_date)} – ${dateText(r.end_date)} · ${r.working_days} working day(s)</div>
                </div>
                ${statusBadge(r.status)}
              </div>`
          )
          .join('')
      : '<div class="empty-state">No leave requests submitted yet.</div>';
  } catch (e) {
    $('balanceGrid').innerHTML = `<div class="loading-box">${escapeHtml(e.message)}</div>`;
    $('overviewRequests').innerHTML = `<div class="loading-box">${escapeHtml(e.message)}</div>`;
  }
}

async function loadHistory() {
  try {
    const reqRes = await api(`/api/leave/requests/${encodeURIComponent(state.employeeId)}`);
    const rows = (reqRes.requests || []).slice().reverse();
    $('historyTable').innerHTML = rows.length
      ? rows
          .map(
            (r) =>
              `<tr>
                <td><strong>${escapeHtml(r.request_id)}</strong><br><span class="muted">${dateText(r.created_at?.slice(0, 10))}</span></td>
                <td>${escapeHtml(r.leave_type)}</td>
                <td>${dateText(r.start_date)} – ${dateText(r.end_date)}</td>
                <td>${r.working_days}</td>
                <td>${statusBadge(r.status)}</td>
                <td>${
                  r.status === 'Pending Approval'
                    ? `<button class="btn-sm" type="button" onclick="cancelRequest('${escapeHtml(r.request_id)}')">Cancel</button>`
                    : '—'
                }</td>
              </tr>`
          )
          .join('')
      : '<tr><td colspan="6" class="empty-state">No leave requests found for this employee.</td></tr>';
  } catch (e) {
    $('historyTable').innerHTML = `<tr><td colspan="6" class="empty-state">${escapeHtml(e.message)}</td></tr>`;
  }
}

async function cancelRequest(requestId) {
  try {
    await api(`/api/leave/cancel/${encodeURIComponent(requestId)}`, {
      method: 'POST',
      body: JSON.stringify({ employee_id: state.employeeId }),
    });
    toast(`Request ${requestId} cancelled`);
    await Promise.all([loadHistory(), loadOverview()]);
  } catch (e) {
    toast(e.message);
  }
}

/* ---------- Agent Activity & Tool Results Rendering (Strict Backend Truth) ---------- */

function resetActivityPanel(subtitle = 'Waiting for your request') {
  $('activitySubtitle').textContent = subtitle;
  $('intentTag').classList.add('hidden');
  document.querySelectorAll('#activityList li').forEach((li) => {
    li.className = '';
  });
}

function setActivityLoading() {
  resetActivityPanel('Executing agent pipeline…');
  const first = document.querySelector('#activityList li[data-step="understand"]');
  if (first) first.classList.add('active');
}

function updateActivityFromResponse(res) {
  resetActivityPanel(`Completed in ${res.latency_ms ?? 0} ms`);
  const intentTag = $('intentTag');
  intentTag.textContent = res.intent || 'unknown';
  intentTag.classList.remove('hidden');

  const actions = new Set(res.actions_taken || []);
  const traceNodes = new Set((res.execution_trace || []).map((t) => t.node));
  const mark = (step, cls = 'done') => {
    const li = document.querySelector(`#activityList li[data-step="${step}"]`);
    if (li) li.classList.add(cls);
  };

  // Every handled response goes through Triage / Understanding
  if (traceNodes.has('TriageAgent') || res.intent) mark('understand', 'done');
  if (actions.has('search_leave_policy')) mark('policy', 'done');
  if (actions.has('get_leave_balance')) mark('balance', 'done');
  if (actions.has('get_holidays') || actions.has('calculate_leave_days')) mark('days', 'done');
  if (actions.has('check_leave_eligibility')) mark('eligibility', 'done');
  if (traceNodes.has('AdvisoryAgent') || res.intent === 'insufficient_balance' || res.intent === 'policy_question') {
    mark('recommend', 'done');
  }
  if (res.requires_confirmation) {
    mark('confirm', 'active');
  }
  if (actions.has('save_leave_request') && res.request_status === 'Pending Approval') {
    mark('confirm', 'done');
    mark('save', 'success');
  }
}

function renderToolResults(res) {
  const container = $('toolResultsBody');
  const tools = res.tool_results || {};
  const blocks = [];

  // 1. Employee & Balance block
  const bal = tools.get_leave_balance;
  const elig = res.eligibility || tools.check_leave_eligibility;
  if (bal?.ok || elig?.employee_id) {
    const empName = elig?.employee_name || bal?.employee_name || '—';
    const empId = elig?.employee_id || bal?.employee_id || '—';
    const loc = elig?.location || bal?.location || '—';
    let rows = `
      <div class="kv-row"><span>Employee</span><strong>${escapeHtml(empName)} (${escapeHtml(empId)})</strong></div>
      <div class="kv-row"><span>Location</span><strong>${escapeHtml(loc)}</strong></div>
    `;
    if (elig && typeof elig.actual_balance === 'number') {
      rows += `<div class="kv-row"><span>Actual Balance</span><strong>${elig.actual_balance} day(s)</strong></div>`;
      if (typeof elig.reserved_days === 'number') {
        rows += `<div class="kv-row"><span>Pending Reserved</span><strong>${elig.reserved_days} day(s)</strong></div>`;
      }
      if (typeof elig.available_to_request === 'number') {
        rows += `<div class="kv-row"><span>Available to Request</span><strong>${elig.available_to_request} day(s)</strong></div>`;
      }
    } else if (bal?.ok && typeof bal.available_balance === 'number') {
      rows += `<div class="kv-row"><span>${escapeHtml(bal.leave_type)} Balance</span><strong>${bal.available_balance} day(s)</strong></div>`;
    } else if (bal?.ok && bal.balances) {
      Object.entries(bal.balances).forEach(([k, v]) => {
        rows += `<div class="kv-row"><span>${escapeHtml(k)}</span><strong>${v} day(s)</strong></div>`;
      });
    }
    blocks.push(`<div class="kv-block"><h4>Employee &amp; Balance</h4>${rows}</div>`);
  }

  // 2. Working Days & Holidays block
  const calc = tools.calculate_leave_days || elig?.calculation;
  if (calc?.ok) {
    const wknds = (calc.excluded_weekends || []).length;
    const hols = (calc.excluded_holidays || []).map((h) => `${h.date} (${h.name})`).join(', ') || 'None';
    blocks.push(`
      <div class="kv-block">
        <h4>Working-Day Calculation</h4>
        <div class="kv-row"><span>Date Range</span><strong>${escapeHtml(calc.start_date)} → ${escapeHtml(calc.end_date)}</strong></div>
        <div class="kv-row"><span>Total Calendar Days</span><strong>${calc.total_calendar_days}</strong></div>
        <div class="kv-row"><span>Working Days</span><strong>${calc.working_days}</strong></div>
        <div class="kv-row"><span>Excluded Weekends</span><strong>${wknds}</strong></div>
        <div class="kv-row"><span>Excluded Holidays</span><strong>${escapeHtml(hols)}</strong></div>
      </div>
    `);
  }

  // 3. Eligibility & Alternatives block
  if (elig && elig.ok) {
    const statusText = elig.eligible ? 'Eligible' : `Ineligible (${elig.reason_code || 'policy'})`;
    let extra = `<div class="kv-row"><span>Status</span><strong>${escapeHtml(statusText)}</strong></div>`;
    if (elig.shortfall > 0) {
      extra += `<div class="kv-row"><span>Shortfall</span><strong>${elig.shortfall} day(s)</strong></div>`;
    }
    if (Array.isArray(elig.alternatives) && elig.alternatives.length) {
      extra += `<ul class="alt-list">${elig.alternatives.map((a) => `<li>${escapeHtml(a)}</li>`).join('')}</ul>`;
    }
    blocks.push(`<div class="kv-block"><h4>Eligibility Result</h4>${extra}</div>`);
  }

  // 4. Saved Request block
  const saved = tools.save_leave_request;
  if (saved) {
    blocks.push(`
      <div class="kv-block">
        <h4>Submission Status</h4>
        <div class="kv-row"><span>Request ID</span><strong>${escapeHtml(saved.request_id || '—')}</strong></div>
        <div class="kv-row"><span>Status</span><strong>${escapeHtml(saved.status || '—')}</strong></div>
        <div class="kv-row"><span>Balance Deducted</span><strong>${saved.balance_deducted ? 'Yes' : 'No'}</strong></div>
      </div>
    `);
  }

  // 5. Policy References block
  const refs = res.policy_references || [];
  if (refs.length) {
    const refHtml = refs
      .map(
        (r) =>
          `<div class="policy-ref-item"><strong>${escapeHtml(r.source_reference)}</strong> (score: ${r.relevance_score})</div>`
      )
      .join('');
    blocks.push(`<div class="kv-block"><h4>Policy Sources</h4>${refHtml}</div>`);
  }

  if (!blocks.length) {
    container.className = 'tool-results-empty';
    container.textContent = res.request_status
      ? `Status: ${res.request_status}. No additional tool payload returned.`
      : 'No tool lookups were required for this turn.';
  } else {
    container.className = '';
    container.innerHTML = blocks.join('');
  }
}

function appendChatMessage(role, text) {
  const box = $('chatMessages');
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = `
    <div class="msg-role">${role === 'user' ? 'Employee' : 'AI Leave Assistant'}</div>
    <div class="msg-body">${escapeHtml(text)}</div>
  `;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function sendChatMessage(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

  appendChatMessage('user', trimmed);
  $('chatConfirmBanner').classList.add('hidden');
  setActivityLoading();
  $('chatSendBtn').disabled = true;

  try {
    const res = await api('/api/chat', {
      method: 'POST',
      body: JSON.stringify({
        session_id: state.sessionId,
        employee_id: state.employeeId,
        message: trimmed,
      }),
    });
    appendChatMessage('assistant', res.message);
    updateActivityFromResponse(res);
    renderToolResults(res);

    if (res.requires_confirmation) {
      const elig = res.eligibility || {};
      const calc = elig.calculation || {};
      $('chatConfirmSummary').textContent =
        `${elig.leave_type || ''} Leave · ${calc.start_date || ''} to ${calc.end_date || ''} (${elig.requested_working_days ?? ''} working day(s)) for ${elig.employee_id || state.employeeId}.`;
      $('chatConfirmBanner').classList.remove('hidden');
    }

    await loadOverview();
  } catch (e) {
    appendChatMessage('assistant', `Error: ${e.message}`);
    resetActivityPanel('Request failed');
  } finally {
    $('chatSendBtn').disabled = false;
  }
}

async function confirmChatSubmission() {
  $('chatConfirmBanner').classList.add('hidden');
  setActivityLoading();
  try {
    const res = await api('/api/leave/confirm', {
      method: 'POST',
      body: JSON.stringify({ session_id: state.sessionId, confirmation: true }),
    });
    appendChatMessage('assistant', res.message);
    updateActivityFromResponse(res);
    renderToolResults(res);
    if (res.request_status === 'Pending Approval') {
      toast('Leave request submitted (Pending Approval)');
    }
    await loadOverview();
  } catch (e) {
    appendChatMessage('assistant', `Confirmation failed: ${e.message}`);
    resetActivityPanel('Confirmation failed');
  }
}

async function cancelChatSubmission() {
  $('chatConfirmBanner').classList.add('hidden');
  await sendChatMessage('Cancel');
}

/* ---------- Secondary Form & Policy Search ---------- */

async function handleLeaveForm(event) {
  event.preventDefault();
  const box = $('eligibilityResult');
  box.className = 'result-box';
  box.textContent = 'Checking eligibility…';
  box.classList.remove('hidden');
  try {
    const res = await api('/api/leave/check', {
      method: 'POST',
      body: JSON.stringify({
        session_id: state.sessionId,
        employee_id: state.employeeId,
        leave_type: $('leaveType').value,
        start_date: $('startDate').value,
        end_date: $('endDate').value,
      }),
    });
    const eligible = Boolean(res.eligibility?.eligible);
    box.classList.add(eligible ? 'success' : 'warning');
    box.innerHTML = `<strong>${eligible ? 'Eligible' : 'Not Eligible'}</strong><br>${escapeHtml(res.message)}${
      eligible ? '<br><button class="btn-primary" id="formConfirmBtn" type="button" style="margin-top:10px">Confirm &amp; Submit Request</button>' : ''
    }`;
    if (eligible) {
      $('formConfirmBtn').onclick = async () => {
        try {
          const conf = await api('/api/leave/confirm', {
            method: 'POST',
            body: JSON.stringify({
              session_id: state.sessionId,
              reason: $('reason').value || 'Employee leave request',
              confirmation: true,
            }),
          });
          box.className = 'result-box success';
          box.innerHTML = `<strong>${escapeHtml(conf.request_status || 'Pending Approval')}</strong><br>${escapeHtml(conf.message)}`;
          toast('Leave request saved as Pending Approval');
          await loadOverview();
        } catch (err) {
          box.className = 'result-box error';
          box.textContent = err.message;
        }
      };
    }
  } catch (e) {
    box.className = 'result-box error';
    box.textContent = e.message;
  }
}

async function searchPolicy() {
  const q = $('policyQuery').value.trim();
  if (!q) return;
  $('policyResults').innerHTML = '<div class="card empty-state">Searching policy handbook…</div>';
  try {
    const res = await api(`/api/policy/search?q=${encodeURIComponent(q)}&top_k=5`);
    $('policyResults').innerHTML = res.results?.length
      ? res.results
          .map(
            (r) =>
              `<article class="card policy-card">
                <h3>${escapeHtml(r.section_name)}</h3>
                <p>${escapeHtml(r.content)}</p>
                <div class="policy-source">${escapeHtml(r.source_reference)} · relevance ${r.relevance_score} · backend: ${escapeHtml(res.backend)}</div>
              </article>`
          )
          .join('')
      : `<div class="card empty-state">${escapeHtml(res.message || 'No matching policy found. Please contact HR.')}</div>`;
  } catch (e) {
    $('policyResults').innerHTML = `<div class="card empty-state">${escapeHtml(e.message)}</div>`;
  }
}

/* ---------- Event Wiring ---------- */

window.cancelRequest = cancelRequest;

document.querySelectorAll('.nav-item').forEach((btn) => {
  btn.onclick = () => showView(btn.dataset.view);
});

document.querySelectorAll('[data-go]').forEach((btn) => {
  btn.onclick = () => showView(btn.dataset.go);
});

document.querySelectorAll('.chip-btn').forEach((btn) => {
  btn.onclick = () => sendChatMessage(btn.dataset.prompt);
});

$('chatForm').onsubmit = (e) => {
  e.preventDefault();
  const val = $('chatInput').value;
  $('chatInput').value = '';
  sendChatMessage(val);
};

$('newSessionBtn').onclick = () => {
  state.sessionId = `ui-${state.employeeId}-${Date.now()}`;
  $('chatMessages').innerHTML = `
    <div class="msg assistant">
      <div class="msg-role">AI Leave Assistant</div>
      <div class="msg-body">New session started for ${escapeHtml(state.employeeId)}. How can I help you today?</div>
    </div>
  `;
  $('chatConfirmBanner').classList.add('hidden');
  resetActivityPanel();
  $('toolResultsBody').className = 'tool-results-empty';
  $('toolResultsBody').textContent = 'Send a message to inspect real-time employee lookups, working-day breakdowns, eligibility checks, and policy citations.';
};

$('chatConfirmBtn').onclick = confirmChatSubmission;
$('chatCancelBtn').onclick = cancelChatSubmission;

$('switchEmployeeBtn').onclick = () => {
  $('employeeOptions').innerHTML = state.employees
    .map(
      (e) =>
        `<button class="employee-option" type="button" data-id="${escapeHtml(e.employee_id)}">
          <strong>${escapeHtml(e.employee_name)}</strong>
          <small>${escapeHtml(e.employee_id)} · ${escapeHtml(e.department)} · ${escapeHtml(e.location)}</small>
        </button>`
    )
    .join('');
  document.querySelectorAll('.employee-option').forEach((b) => {
    b.onclick = () => selectEmployee(b.dataset.id);
  });
  $('employeeModal').classList.remove('hidden');
};

$('closeEmployeeModal').onclick = () => $('employeeModal').classList.add('hidden');
$('leaveForm').onsubmit = handleLeaveForm;
$('policySearchBtn').onclick = searchPolicy;
$('policyQuery').onkeydown = (e) => {
  if (e.key === 'Enter') searchPolicy();
};

const todayIso = new Date().toISOString().slice(0, 10);
$('startDate').min = todayIso;
$('endDate').min = todayIso;

loadHealth();
loadEmployees();
