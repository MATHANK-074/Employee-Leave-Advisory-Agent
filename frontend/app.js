/* ==========================================================================
   LeaveSphere · HCL HR Advisory Workspace
   Clean Vanilla JS client wired strictly to existing FastAPI endpoints.
   ========================================================================== */

const state = {
  employeeId: localStorage.getItem('leaveEmployee') || 'E1042',
  employees: [],
  activeEmployee: null,
  balances: {},
  requests: [],
  policySections: [],
  conversations: {}, // { [sessionId]: { id, title, employeeId, messages: [], lastResponse: null } }
  activeSessionId: null,
  drawerOpen: false,
  requestFilter: 'ALL',
  requestSearch: '',
  applyCheckResult: null,
};

const $ = (id) => document.getElementById(id);

const escapeHtml = (s) =>
  String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const refreshIcons = () => {
  if (window.lucide && typeof window.lucide.createIcons === 'function') {
    window.lucide.createIcons();
  }
};

const dateText = (s) => {
  if (!s) return '—';
  const d = new Date(`${s}T00:00:00`);
  return Number.isNaN(d.getTime())
    ? s
    : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
};

function initials(name) {
  const parts = String(name || '').trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return '--';
  return (parts[0][0] + (parts[1]?.[0] || '')).toUpperCase();
}

/* XSS-safe Markdown renderer */
function renderMarkdown(raw) {
  const escaped = escapeHtml(raw || '');
  const lines = escaped.split(/\r?\n/);
  const html = [];
  let inList = false;

  const formatInline = (line) =>
    line
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/`([^`]+)`/g, '<span class="policy-pill-inline">$1</span>');

  for (const line of lines) {
    const trimmed = line.trim();
    const bulletMatch = trimmed.match(/^[-*]\s+(.+)$/);
    const numMatch = trimmed.match(/^\d+\.\s+(.+)$/);

    if (bulletMatch || numMatch) {
      if (!inList) {
        html.push('<ul>');
        inList = true;
      }
      html.push(`<li>${formatInline((bulletMatch || numMatch)[1])}</li>`);
    } else {
      if (inList) {
        html.push('</ul>');
        inList = false;
      }
      if (trimmed) {
        html.push(`<p>${formatInline(trimmed)}</p>`);
      }
    }
  }
  if (inList) html.push('</ul>');
  return html.join('');
}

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

let toastTimer = null;
function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 3200);
}

function statusBadge(status) {
  const low = String(status || '').toLowerCase();
  const cls = low.includes('approved')
    ? 'approved'
    : low.includes('rejected') || low.includes('cancelled') || low.includes('ineligible')
      ? 'rejected'
      : '';
  return `<span class="status-badge ${cls}">${escapeHtml(status)}</span>`;
}

/* ==========================================================================
   Navigation & Shell Controls
   ========================================================================== */

function showView(view) {
  document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
  const target = $(`${view}View`);
  if (target) target.classList.add('active');

  document.querySelectorAll('.nav-link').forEach((n) => n.classList.toggle('active', n.dataset.view === view));
  closeMobileSidebar();

  if (view === 'overview') loadOverview();
  if (view === 'history') loadHistory();
  if (view === 'policy') loadPolicySections();
  if (view === 'apply') initApplyDefaults();
  refreshIcons();
}

function toggleSidebarCollapse() {
  $('workspaceRoot').classList.toggle('sidebar-collapsed');
  const collapsed = $('workspaceRoot').classList.contains('sidebar-collapsed');
  localStorage.setItem('leaveSidebarCollapsed', collapsed ? '1' : '0');
}

function openMobileSidebar() {
  $('workspaceRoot').classList.add('mobile-sidebar-open');
  $('mobileBackdrop').classList.remove('hidden');
}

function closeMobileSidebar() {
  $('workspaceRoot').classList.remove('mobile-sidebar-open');
  $('mobileBackdrop').classList.add('hidden');
}

function setActivityDrawer(open) {
  state.drawerOpen = open;
  $('activityDrawer').classList.toggle('hidden', !open);
  if ($('toggleActivityBtn')) $('toggleActivityBtn').classList.toggle('active', open);
}

/* ==========================================================================
   Health, Employee Context & Notifications
   ========================================================================== */

async function loadHealth() {
  try {
    const h = await api('/health');
    $('systemStatusBadge').classList.remove('offline');
    $('systemStatusBadge').title = `System: Online (${h.provider_mode || 'deterministic'})`;
  } catch (_) {
    $('systemStatusBadge').classList.add('offline');
    $('systemStatusBadge').title = 'System: Offline';
  }
}

async function loadEmployees() {
  try {
    const data = await api('/api/employees');
    state.employees = data.employees || [];
    if (state.employees.length && !state.employees.some((e) => e.employee_id === state.employeeId)) {
      state.employeeId = state.employees[0].employee_id;
    }
    renderEmployeeSwitcher();
    await loadEmployeeContext();
  } catch (err) {
    toast(`Could not load employee directory: ${err.message}`);
  }
}

async function loadEmployeeContext() {
  try {
    const [balData, reqData] = await Promise.all([
      api(`/api/leave/balance/${encodeURIComponent(state.employeeId)}`),
      api(`/api/leave/requests/${encodeURIComponent(state.employeeId)}`),
    ]);
    state.activeEmployee = balData;
    state.balances = balData.balances || {};
    state.requests = reqData.requests || [];

    $('profileAvatar').textContent = initials(balData.employee_name);
    $('profileName').textContent = balData.employee_name;
    $('profileMeta').textContent = `${balData.employee_id} · ${balData.location}`;

    $('headerEmpName').textContent = balData.employee_name;
    $('headerEmpId').textContent = balData.employee_id;
    $('headerEmpMeta').textContent = `${balData.department} · ${balData.location}`;

    const pills = ['Annual', 'Sick', 'Casual']
      .filter((k) => state.balances[k] !== undefined)
      .map((k) => `<span class="bal-pill">${escapeHtml(k)} <strong>${escapeHtml(state.balances[k])}d</strong></span>`)
      .join('');
    $('headerBalances').innerHTML = pills;

    renderNotifications();
    renderChatHistory();
  } catch (err) {
    toast(`Failed to load employee context: ${err.message}`);
  }
}

function renderEmployeeSwitcher() {
  const list = $('employeeList');
  list.innerHTML = state.employees
    .map(
      (e) => `
      <button class="employee-option ${e.employee_id === state.employeeId ? 'active' : ''}" type="button" data-eid="${escapeHtml(e.employee_id)}">
        <div>
          <strong>${escapeHtml(e.employee_name)}</strong>
          <div class="muted" style="font-size:12px">${escapeHtml(e.department)} · ${escapeHtml(e.location)}</div>
        </div>
        <span class="mono-tag">${escapeHtml(e.employee_id)}</span>
      </button>`
    )
    .join('');

  list.querySelectorAll('.employee-option').forEach((btn) => {
    btn.onclick = async () => {
      state.employeeId = btn.dataset.eid;
      localStorage.setItem('leaveEmployee', state.employeeId);
      $('employeeModal').classList.add('hidden');
      renderEmployeeSwitcher();
      await loadEmployeeContext();
      startNewConversation();
      toast(`Switched active employee to ${state.employeeId}`);
    };
  });
}

function renderNotifications() {
  const items = [];
  const conv = state.conversations[state.activeSessionId];
  if (conv?.lastResponse?.requires_confirmation) {
    items.push({
      title: 'Action Required: Pending Confirmation',
      body: 'Review and confirm your prepared leave request in the AI Assistant.',
    });
  }
  const pendingReqs = state.requests.filter((r) => r.status === 'Pending Approval');
  pendingReqs.slice(0, 4).forEach((r) => {
    items.push({
      title: `${r.request_id} · Pending Approval`,
      body: `${r.leave_type} (${dateText(r.start_date)} – ${dateText(r.end_date)}, ${r.working_days}d)`,
    });
  });

  $('notifDot').classList.toggle('hidden', items.length === 0);
  $('notifCountLabel').textContent = `${items.length} active`;
  $('notifList').innerHTML = items.length
    ? items
      .map(
        (i) => `
        <div class="notif-item">
          <strong>${escapeHtml(i.title)}</strong>
          <span class="muted">${escapeHtml(i.body)}</span>
        </div>`
      )
      .join('')
    : '<div class="muted" style="font-size:12.5px;padding:8px 0">No active notifications.</div>';
}

/* ==========================================================================
   Conversations & AI Assistant Workspace
   ========================================================================== */

function loadStoredConversations() {
  try {
    const raw = localStorage.getItem('leaveAiChats');
    if (raw) state.conversations = JSON.parse(raw);
  } catch (_) {
    state.conversations = {};
  }
}

function saveStoredConversations() {
  try {
    localStorage.setItem('leaveAiChats', JSON.stringify(state.conversations));
  } catch (_) { }
}

function startNewConversation() {
  const id = `ui-${state.employeeId}-${Date.now()}`;
  state.conversations[id] = {
    id,
    title: 'New conversation',
    employeeId: state.employeeId,
    messages: [],
    lastResponse: null,
  };
  state.activeSessionId = id;
  saveStoredConversations();
  renderChatHistory();
  renderActiveConversation();
  showView('chat');
}

function selectConversation(id) {
  if (!state.conversations[id]) return;
  state.activeSessionId = id;
  renderChatHistory();
  renderActiveConversation();
  showView('chat');
}

function renderChatHistory() {
  const list = $('chatHistoryList');
  const items = Object.values(state.conversations)
    .filter((c) => c.employeeId === state.employeeId && c.messages.length > 0)
    .reverse();

  if (!items.length) {
    list.innerHTML = '<div class="muted" style="padding:6px 10px;font-size:12px">No recent conversations</div>';
    return;
  }

  list.innerHTML = items
    .map(
      (c) =>
        `<button class="history-item ${c.id === state.activeSessionId ? 'active' : ''}" type="button" data-cid="${escapeHtml(c.id)}" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</button>`
    )
    .join('');

  list.querySelectorAll('.history-item').forEach((btn) => {
    btn.onclick = () => selectConversation(btn.dataset.cid);
  });
}

function renderActiveConversation() {
  const conv = state.conversations[state.activeSessionId];
  const thread = $('messageThread');
  const empty = $('emptyChatState');

  if (!conv || !conv.messages.length) {
    empty.classList.remove('hidden');
    thread.innerHTML = '';
    renderActivityDrawer(null);
    return;
  }

  empty.classList.add('hidden');
  thread.innerHTML = '';
  conv.messages.forEach((m, idx) => {
    appendMessageNode(m.role, m.text, m.response || null, idx === conv.messages.length - 1);
  });
  renderActivityDrawer(conv.lastResponse);
  renderNotifications();
  scrollToBottom();
  refreshIcons();
}

function scrollToBottom() {
  const scroller = $('chatScroll');
  scroller.scrollTop = scroller.scrollHeight;
}

function appendMessageNode(role, text, response, isLatest) {
  const thread = $('messageThread');
  const row = document.createElement('div');
  row.className = `msg-row ${role}`;

  if (role === 'user') {
    row.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
    thread.appendChild(row);
    return;
  }

  const intentChip = response?.intent
    ? `<span class="intent-chip">${escapeHtml(response.intent)}${response.latency_ms ? ` · ${escapeHtml(response.latency_ms)}ms` : ''}</span>`
    : '';

  const citations = (response?.policy_references || []).length
    ? `
      <div class="msg-citations">
        <span class="citation-label">Policy Sources:</span>
        ${response.policy_references
      .map(
        (r) =>
          `<button class="citation-chip" type="button" data-section="${escapeHtml(r.section_name || '')}">
                <i data-lucide="file-text"></i>
                <span>${escapeHtml(r.section_name || r.document_name)}</span>
              </button>`
      )
      .join('')}
      </div>`
    : '';

  const confirmHtml =
    isLatest && response?.requires_confirmation && response?.eligibility
      ? buildConfirmationCard(response.eligibility)
      : '';

  row.innerHTML = `
    <div class="msg-avatar" aria-hidden="true">AI</div>
    <div class="msg-content-wrap">
      <div class="msg-head">
        <div class="msg-author">LeaveSphere Advisory</div>
        ${intentChip}
      </div>
      <div class="msg-body">${renderMarkdown(text)}</div>
      ${citations}
      ${confirmHtml}
    </div>
  `;

  thread.appendChild(row);

  row.querySelectorAll('.citation-chip').forEach((chip) => {
    chip.onclick = () => {
      setActivityDrawer(true);
    };
  });

  if (isLatest && response?.requires_confirmation && response?.eligibility) {
    const confirmBtn = row.querySelector('[data-action="confirm-leave"]');
    const cancelBtn = row.querySelector('[data-action="cancel-leave"]');
    if (confirmBtn) confirmBtn.onclick = () => handleConfirmSubmission(response.eligibility, confirmBtn);
    if (cancelBtn) cancelBtn.onclick = () => sendChatMessage('Cancel this leave request');
  }
}

function buildConfirmationCard(elig) {
  const calc = elig.calculation || {};
  const wknds = (calc.excluded_weekends || []).length;
  const hols = (calc.excluded_holidays || []).map((h) => `${h.date} (${h.name})`).join(', ') || 'None';
  const bal = elig.available_balance !== undefined ? `${elig.available_balance} days` : '—';

  return `
    <div class="confirm-card">
      <div class="confirm-card-head">
        <strong><i data-lucide="clipboard-check"></i> Leave Request Confirmation</strong>
        <span class="status-badge approved">Auto-Approved on Confirm</span>
      </div>
      <div class="confirm-grid">
        <div class="confirm-cell"><small>Employee</small><strong>${escapeHtml(elig.employee_name || state.employeeId)} (${escapeHtml(elig.employee_id || state.employeeId)})</strong></div>
        <div class="confirm-cell"><small>Leave Type</small><strong>${escapeHtml(elig.leave_type)}</strong></div>
        <div class="confirm-cell"><small>Eligibility</small><strong>${elig.eligible ? 'Eligible' : 'Ineligible'}</strong></div>
        <div class="confirm-cell"><small>Start Date</small><strong>${dateText(calc.start_date)}</strong></div>
        <div class="confirm-cell"><small>End Date</small><strong>${dateText(calc.end_date)}</strong></div>
        <div class="confirm-cell"><small>Working Days</small><strong>${escapeHtml(elig.requested_working_days)} working day(s)</strong></div>
        <div class="confirm-cell"><small>Excluded Weekends</small><strong>${wknds} day(s)</strong></div>
        <div class="confirm-cell"><small>Excluded Holidays</small><strong>${escapeHtml(hols)}</strong></div>
        <div class="confirm-cell"><small>Available Balance</small><strong>${escapeHtml(bal)}</strong></div>
      </div>
      <div class="confirm-meta-note">
        Agentic AI Approval: Once you confirm, this eligible request is <strong>Approved immediately</strong> and your leave balance is updated.
      </div>
      <div class="confirm-actions">
        <button class="btn-secondary" type="button" data-action="cancel-leave">Cancel</button>
        <button class="btn-primary" type="button" data-action="confirm-leave">
          <i data-lucide="check"></i>
          <span>Confirm &amp; Submit</span>
        </button>
      </div>
    </div>
  `;
}

async function handleConfirmSubmission(elig, btn) {
  const calc = elig.calculation || {};
  btn.disabled = true;
  try {
    const res = await api('/api/leave/confirm', {
      method: 'POST',
      body: JSON.stringify({
        employee_id: elig.employee_id || state.employeeId,
        leave_type: elig.leave_type,
        start_date: calc.start_date,
        end_date: calc.end_date,
        reason: 'Employee leave request',
        confirmation: true,
        session_id: state.activeSessionId,
      }),
    });
    const conv = state.conversations[state.activeSessionId];
    if (conv) {
      conv.messages.push({ role: 'assistant', text: res.message, response: res });
      conv.lastResponse = res;
      saveStoredConversations();
      renderActiveConversation();
    }
    await loadEmployeeContext();
    toast(res.message);
  } catch (err) {
    btn.disabled = false;
    toast(`Submission error: ${err.message}`);
  }
}

async function sendChatMessage(rawText) {
  const text = rawText.trim();
  if (!text) return;

  if (!state.activeSessionId || !state.conversations[state.activeSessionId]) {
    startNewConversation();
  }
  const conv = state.conversations[state.activeSessionId];
  if (!conv.messages.length) {
    conv.title = text.length > 42 ? `${text.slice(0, 42)}…` : text;
  }

  conv.messages.push({ role: 'user', text });
  saveStoredConversations();
  renderChatHistory();
  $('emptyChatState').classList.add('hidden');
  appendMessageNode('user', text, null, false);

  // Typing indicator
  const typingRow = document.createElement('div');
  typingRow.className = 'msg-row assistant';
  typingRow.innerHTML = `
    <div class="msg-avatar" aria-hidden="true">AI</div>
    <div class="msg-content-wrap">
      <div class="msg-head"><div class="msg-author">LeaveSphere Advisory</div><span class="intent-chip">thinking</span></div>
      <div class="typing-dots"><span></span><span></span><span></span></div>
    </div>`;
  $('messageThread').appendChild(typingRow);
  scrollToBottom();

  $('sendBtn').disabled = true;
  try {
    const res = await api('/api/chat', {
      method: 'POST',
      body: JSON.stringify({
        message: text,
        session_id: state.activeSessionId,
        employee_id: state.employeeId,
      }),
    });
    typingRow.remove();
    conv.messages.push({ role: 'assistant', text: res.message, response: res });
    conv.lastResponse = res;
    saveStoredConversations();
    renderActiveConversation();
    if (res.request_status === 'Approved' || res.request_status === 'Pending Approval' || res.intent === 'confirm_submission') {
      await loadEmployeeContext();
    }
  } catch (err) {
    typingRow.remove();
    toast(`Agent error: ${err.message}`);
  } finally {
    $('sendBtn').disabled = false;
  }
}

/* ==========================================================================
   Agentic AI Activity Drawer (Phase 5 — strictly real backend trace)
   ========================================================================== */

function renderActivityDrawer(res) {
  const body = $('drawerBody');
  const countEl = $('activityCount');

  if (!res) {
    $('drawerMeta').textContent = 'No tool executions yet';
    if (countEl) countEl.classList.add('hidden');
    body.innerHTML = `
      <div class="drawer-empty">
        <i data-lucide="workflow"></i>
        <p>Send a message in the AI Assistant to inspect real execution traces, intent classification, tool outputs, and grounded policy sources.</p>
      </div>`;
    refreshIcons();
    return;
  }

  const trace = res.execution_trace || [];
  const tools = Object.entries(res.tool_results || {});
  const refs = res.policy_references || [];
  const stepCount = trace.length || tools.length;

  $('drawerMeta').textContent = `Intent: ${res.intent} · ${res.provider_mode || 'deterministic'}${res.latency_ms ? ` · ${res.latency_ms}ms` : ''}`;
  if (countEl) {
    countEl.textContent = String(stepCount);
    countEl.classList.toggle('hidden', stepCount === 0);
  }

  const traceHtml = trace.length
    ? `
      <div>
        <div class="trace-section-title">Execution Pipeline (${trace.length} steps)</div>
        <div class="trace-list">
          ${trace
      .map(
        (t) => `
            <div class="trace-step">
              <div class="trace-step-top">
                <strong>${escapeHtml(t.step)}</strong>
                <span class="trace-status ${escapeHtml(t.status)}">${escapeHtml(t.status)}</span>
              </div>
              <div class="trace-detail">${escapeHtml(t.detail || '')}</div>
            </div>`
      )
      .join('')}
        </div>
      </div>`
    : '';

  const toolsHtml = tools.length
    ? `
      <div>
        <div class="trace-section-title">Tool Results (${tools.length})</div>
        <div class="trace-list">
          ${tools
      .map(
        ([name, payload]) => `
            <details class="tool-card" open>
              <summary>
                <span>${escapeHtml(name)}</span>
                <span class="trace-status">${payload?.ok === false ? 'error' : 'executed'}</span>
              </summary>
              <pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>
            </details>`
      )
      .join('')}
        </div>
      </div>`
    : '';

  const sourcesHtml = refs.length
    ? `
      <div>
        <div class="trace-section-title">Policy Sources (${refs.length})</div>
        <div class="trace-list">
          ${refs
      .map(
        (r) => `
            <div class="source-card">
              <div class="source-card-top">
                <strong>${escapeHtml(r.section_name || 'Policy Section')}</strong>
                ${r.score !== undefined ? `<span class="score-pill">${Number(r.score).toFixed(3)}</span>` : ''}
              </div>
              <div class="source-file">${escapeHtml(r.document_name || 'leave_policy.md')} · ${escapeHtml(r.source_reference || '')}</div>
              <div class="source-snippet">${escapeHtml((r.content || '').slice(0, 240))}${(r.content || '').length > 240 ? '…' : ''}</div>
            </div>`
      )
      .join('')}
        </div>
      </div>`
    : '';

  body.innerHTML =
    traceHtml + toolsHtml + sourcesHtml ||
    '<div class="drawer-empty"><p>No backend tool calls were required for this response.</p></div>';
  refreshIcons();
}

/* ==========================================================================
   Overview Dashboard (Phase 7)
   ========================================================================== */

async function loadOverview() {
  await loadEmployeeContext();
  const emp = state.activeEmployee;
  if (emp) {
    $('overviewWelcomeTitle').textContent = `Welcome back, ${emp.employee_name}`;
    $('overviewWelcomeSub').textContent = `${emp.employee_id} · ${emp.department} · ${emp.location}`;
  }

  const entries = Object.entries(state.balances);
  $('overviewBalances').innerHTML = entries.length
    ? entries
      .map(
        ([type, days]) => `
        <div class="stat-card">
          <div class="stat-card-label">${escapeHtml(type)} Leave</div>
          <div class="stat-card-value">${escapeHtml(days)} <span style="font-size:14px;font-weight:500;color:var(--text-muted)">days</span></div>
          <div class="stat-card-sub">Available verified balance</div>
        </div>`
      )
      .join('')
    : '<div class="surface-block muted">No balance records found.</div>';

  const recent = state.requests.slice(0, 4);
  $('overviewRequests').innerHTML = recent.length
    ? recent
      .map(
        (r) => `
        <div class="list-row">
          <div>
            <strong>${escapeHtml(r.leave_type)} · ${escapeHtml(r.working_days)} working day(s)</strong>
            <small>${escapeHtml(r.request_id)} · ${dateText(r.start_date)} – ${dateText(r.end_date)}</small>
          </div>
          ${statusBadge(r.status)}
        </div>`
      )
      .join('')
    : '<div class="muted" style="font-size:13px">No leave requests submitted yet.</div>';

  // Load real monthly working days & holidays via read-only agent query
  try {
    const calRes = await api('/api/chat', {
      method: 'POST',
      body: JSON.stringify({
        message: 'How many working days in this month?',
        session_id: `overview-cal-${state.employeeId}`,
        employee_id: state.employeeId,
      }),
    });
    const calc = calRes.tool_results?.calculate_leave_days;
    if (calc?.ok) {
      $('overviewMonthLabel').textContent = `${calc.start_date} to ${calc.end_date} · ${emp?.location || ''}`;
      const hols = calc.excluded_holidays || [];
      const holRows = hols.length
        ? hols
          .map(
            (h) => `
            <div class="list-row">
              <div>
                <strong>${escapeHtml(h.name)}</strong>
                <small>${dateText(h.date)} · Weekday holiday</small>
              </div>
              <span class="mono-tag">Holiday</span>
            </div>`
          )
          .join('')
        : '<div class="muted" style="font-size:12.5px">No weekday holidays remaining in this month.</div>';

      $('overviewHolidays').innerHTML = `
        <div class="list-row">
          <div>
            <strong>Monthly Working-Day Summary</strong>
            <small>${calc.total_calendar_days} calendar days · ${(calc.excluded_weekends || []).length} weekend days</small>
          </div>
          <span class="mono-tag">${calc.working_days} working days</span>
        </div>
        ${holRows}`;
    }
  } catch (_) {
    $('overviewHolidays').innerHTML = '<div class="muted" style="font-size:13px">Calendar summary unavailable.</div>';
  }
}

/* ==========================================================================
   Request Leave Form (Phase 8)
   ========================================================================== */

function initApplyDefaults() {
  if (!$('applyStartDate').value) {
    const tomorrow = new Date();
    tomorrow.setDate(tomorrow.getDate() + 1);
    const iso = tomorrow.toISOString().slice(0, 10);
    $('applyStartDate').value = iso;
    $('applyEndDate').value = iso;
  }
}

async function handleCheckEligibility(e) {
  e.preventDefault();
  const leaveType = $('applyLeaveType').value;
  const startDate = $('applyStartDate').value;
  const endDate = $('applyEndDate').value;
  const preview = $('applyPreviewCard');

  $('applyCheckBtn').disabled = true;
  preview.innerHTML = '<div class="skeleton-card"></div>';

  try {
    const res = await api('/api/leave/check', {
      method: 'POST',
      body: JSON.stringify({
        employee_id: state.employeeId,
        leave_type: leaveType,
        start_date: startDate,
        end_date: endDate,
        session_id: `apply-form-${state.employeeId}`,
      }),
    });
    state.applyCheckResult = res;
    renderApplyPreview(res);
  } catch (err) {
    preview.innerHTML = `<div class="muted">Eligibility check failed: ${escapeHtml(err.message)}</div>`;
  } finally {
    $('applyCheckBtn').disabled = false;
    refreshIcons();
  }
}

function renderApplyPreview(res) {
  const preview = $('applyPreviewCard');
  const elig = res.eligibility || {};
  const calc = elig.calculation || {};
  const hols = (calc.excluded_holidays || []).map((h) => `${h.date} (${h.name})`).join(', ') || 'None';
  const isOk = Boolean(elig.eligible);

  preview.innerHTML = `
    <div class="block-head">
      <div>
        <h3>Eligibility Preview</h3>
        <small class="muted">${escapeHtml(elig.leave_type || '')} · ${dateText(calc.start_date)} – ${dateText(calc.end_date)}</small>
      </div>
      ${statusBadge(isOk ? 'Eligible' : res.request_status || 'Ineligible')}
    </div>
    <p style="margin:0 0 14px;font-size:13.5px;color:var(--text-secondary)">${escapeHtml(res.message || elig.reason || '')}</p>
    <div class="confirm-grid" style="padding:0 0 14px">
      <div class="confirm-cell"><small>Working Days</small><strong>${escapeHtml(elig.requested_working_days ?? '—')}</strong></div>
      <div class="confirm-cell"><small>Weekends Excluded</small><strong>${(calc.excluded_weekends || []).length}</strong></div>
      <div class="confirm-cell"><small>Available Balance</small><strong>${elig.available_balance !== undefined ? `${elig.available_balance}d` : '—'}</strong></div>
    </div>
    <div style="font-size:12.5px;color:var(--text-muted);margin-bottom:14px">
      <strong>Excluded Holidays:</strong> ${escapeHtml(hols)}
    </div>
    ${isOk
      ? `<button class="btn-primary" id="applySubmitConfirmBtn" type="button" style="width:100%">
             <i data-lucide="check-circle"></i>
             <span>Confirm &amp; Submit Leave Request</span>
           </button>`
      : ''
    }
  `;

  const submitBtn = $('applySubmitConfirmBtn');
  if (submitBtn) {
    submitBtn.onclick = async () => {
      submitBtn.disabled = true;
      try {
        const confirmRes = await api('/api/leave/confirm', {
          method: 'POST',
          body: JSON.stringify({
            employee_id: state.employeeId,
            leave_type: $('applyLeaveType').value,
            start_date: $('applyStartDate').value,
            end_date: $('applyEndDate').value,
            reason: $('applyReason').value.trim() || 'Employee leave request',
            confirmation: true,
            session_id: `apply-form-${state.employeeId}`,
          }),
        });
        toast(confirmRes.message);
        await loadEmployeeContext();
        showView('history');
      } catch (err) {
        submitBtn.disabled = false;
        toast(`Could not submit: ${err.message}`);
      }
    };
  }
}

/* ==========================================================================
   My Requests (Phase 9)
   ========================================================================== */

async function loadHistory() {
  await loadEmployeeContext();
  renderHistoryTable();
}

function renderHistoryTable() {
  const tbody = $('historyTable');
  const q = state.requestSearch.trim().toLowerCase();
  const filtered = state.requests.filter((r) => {
    const matchesStatus = state.requestFilter === 'ALL' || r.status === state.requestFilter;
    const matchesSearch =
      !q ||
      String(r.request_id || '').toLowerCase().includes(q) ||
      String(r.leave_type || '').toLowerCase().includes(q) ||
      String(r.reason || '').toLowerCase().includes(q);
    return matchesStatus && matchesSearch;
  });

  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted" style="text-align:center;padding:28px">No matching leave requests found.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .map(
      (r) => `
      <tr>
        <td><span class="mono-tag">${escapeHtml(r.request_id)}</span></td>
        <td><strong>${escapeHtml(r.leave_type)}</strong></td>
        <td>${dateText(r.start_date)} – ${dateText(r.end_date)}</td>
        <td>${escapeHtml(r.working_days)}d</td>
        <td class="muted">${dateText(String(r.created_at || '').slice(0, 10))}</td>
        <td>${statusBadge(r.status)}</td>
        <td style="text-align:right;white-space:nowrap">
          <button class="btn-secondary" style="padding:5px 10px;font-size:12px" type="button" data-detail="${escapeHtml(r.request_id)}">Details</button>
          ${r.status === 'Pending Approval' || r.status === 'Approved'
          ? `<button class="btn-danger" type="button" data-cancel="${escapeHtml(r.request_id)}" style="margin-left:6px">Cancel</button>`
          : ''
        }
        </td>
      </tr>`
    )
    .join('');

  tbody.querySelectorAll('[data-detail]').forEach((btn) => {
    btn.onclick = () => openRequestDetail(btn.dataset.detail);
  });

  tbody.querySelectorAll('[data-cancel]').forEach((btn) => {
    btn.onclick = async () => {
      try {
        await api(`/api/leave/cancel/${encodeURIComponent(btn.dataset.cancel)}`, {
          method: 'POST',
          body: JSON.stringify({ employee_id: state.employeeId }),
        });
        toast(`Request ${btn.dataset.cancel} cancelled.`);
        await loadHistory();
      } catch (err) {
        toast(`Cancel failed: ${err.message}`);
      }
    };
  });
}

function openRequestDetail(requestId) {
  const r = state.requests.find((item) => item.request_id === requestId);
  if (!r) return;
  $('reqDetailTitle').textContent = `${r.request_id} · ${r.leave_type} Leave`;
  $('requestDetailBody').innerHTML = `
    <div class="confirm-grid" style="padding:8px 0 12px">
      <div class="confirm-cell"><small>Status</small><div>${statusBadge(r.status)}</div></div>
      <div class="confirm-cell"><small>Working Days</small><strong>${escapeHtml(r.working_days)} day(s)</strong></div>
      <div class="confirm-cell"><small>Submitted</small><strong>${dateText(String(r.created_at || '').slice(0, 10))}</strong></div>
      <div class="confirm-cell"><small>Start Date</small><strong>${dateText(r.start_date)}</strong></div>
      <div class="confirm-cell"><small>End Date</small><strong>${dateText(r.end_date)}</strong></div>
      <div class="confirm-cell"><small>Employee ID</small><strong>${escapeHtml(r.employee_id)}</strong></div>
    </div>
    <div class="surface-block" style="background:var(--bg-canvas);padding:12px 14px">
      <div class="field-label" style="margin-bottom:4px">Reason</div>
      <div style="font-size:13px;color:var(--text-secondary)">${escapeHtml(r.reason || 'Employee leave request')}</div>
    </div>`;
  $('requestDetailModal').classList.remove('hidden');
}

/* ==========================================================================
   Policy Centre (Phase 10)
   ========================================================================== */

async function loadPolicySections() {
  $('policyBackBtn').classList.add('hidden');
  if (state.policySections.length) {
    renderPolicyCategories(state.policySections);
    return;
  }
  try {
    const data = await api('/api/policy/sections');
    state.policySections = data.sections || [];
    renderPolicyCategories(state.policySections);
  } catch (err) {
    $('policyResults').innerHTML = `<div class="surface-block muted">Failed to load policies: ${escapeHtml(err.message)}</div>`;
  }
}

function renderPolicyCategories(sections) {
  $('policyBackBtn').classList.add('hidden');
  if (!sections.length) {
    $('policyResults').innerHTML = '<div class="surface-block muted">No policy sections indexed.</div>';
    return;
  }
  $('policyResults').innerHTML = `
    <div class="policy-grid">
      ${sections
      .map(
        (s, idx) => `
        <article class="policy-card" data-pidx="${idx}" tabindex="0">
          <div class="policy-card-tag">${escapeHtml(s.document_name)}</div>
          <h3>${escapeHtml(s.section_name)}</h3>
          <p>${escapeHtml((s.content || '').slice(0, 150))}${(s.content || '').length > 150 ? '…' : ''}</p>
          <div class="policy-card-foot">Read full policy →</div>
        </article>`
      )
      .join('')}
    </div>`;

  $('policyResults').querySelectorAll('.policy-card').forEach((card) => {
    const open = () => renderPolicyDetail(sections[Number(card.dataset.pidx)]);
    card.onclick = open;
    card.onkeydown = (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        open();
      }
    };
  });
}

function renderPolicyDetail(sec) {
  if (!sec) return;
  $('policyBackBtn').classList.remove('hidden');
  $('policyResults').innerHTML = `
    <div class="policy-detail-card">
      <div class="policy-card-tag">${escapeHtml(sec.document_name)} · ${escapeHtml(sec.source_reference)}</div>
      <h3>${escapeHtml(sec.section_name)}</h3>
      <div class="policy-detail-body">${escapeHtml(sec.content)}</div>
    </div>`;
}

async function searchPolicies() {
  const q = $('policyQuery').value.trim();
  if (!q) {
    renderPolicyCategories(state.policySections);
    return;
  }
  $('policyBackBtn').classList.remove('hidden');
  $('policyResults').innerHTML = '<div class="skeleton-card"></div>';
  try {
    const res = await api(`/api/policy/search?q=${encodeURIComponent(q)}&top_k=5`);
    if (!res.found || !res.results?.length) {
      $('policyResults').innerHTML = `<div class="surface-block muted">${escapeHtml(res.message || 'No matching policy sections found.')}</div>`;
      return;
    }
    $('policyResults').innerHTML = `
      <div class="list-stack">
        ${res.results
        .map(
          (r) => `
          <div class="policy-detail-card">
            <div class="source-card-top">
              <span class="policy-card-tag">${escapeHtml(r.document_name)} · ${escapeHtml(r.source_reference)}</span>
              ${r.score !== undefined ? `<span class="score-pill">Score ${Number(r.score).toFixed(3)}</span>` : ''}
            </div>
            <h3>${escapeHtml(r.section_name)}</h3>
            <div class="policy-detail-body">${escapeHtml(r.content)}</div>
          </div>`
        )
        .join('')}
      </div>`;
  } catch (err) {
    $('policyResults').innerHTML = `<div class="surface-block muted">Search failed: ${escapeHtml(err.message)}</div>`;
  }
}

/* ==========================================================================
   Event Wiring & Initialization
   ========================================================================== */

function bindEvents() {
  $('collapseSidebarBtn').onclick = toggleSidebarCollapse;
  $('mobileMenuBtn').onclick = openMobileSidebar;
  $('mobileBackdrop').onclick = closeMobileSidebar;
  $('newChatBtn').onclick = startNewConversation;

  document.querySelectorAll('.nav-link').forEach((btn) => {
    btn.onclick = () => showView(btn.dataset.view);
  });
  document.querySelectorAll('[data-go]').forEach((btn) => {
    btn.onclick = () => showView(btn.dataset.go);
  });

  if ($('toggleActivityBtn')) $('toggleActivityBtn').onclick = () => setActivityDrawer(!state.drawerOpen);
  $('closeActivityBtn').onclick = () => setActivityDrawer(false);

  $('notifBtn').onclick = (e) => {
    e.stopPropagation();
    $('notifPopover').classList.toggle('hidden');
  };
  document.addEventListener('click', (e) => {
    if (!$('notifPopover').contains(e.target) && e.target !== $('notifBtn')) {
      $('notifPopover').classList.add('hidden');
    }
  });

  $('switchEmployeeBtn').onclick = () => $('employeeModal').classList.remove('hidden');
  $('closeEmployeeModal').onclick = () => $('employeeModal').classList.add('hidden');
  $('closeRequestDetailModal').onclick = () => $('requestDetailModal').classList.add('hidden');

  document.querySelectorAll('.suggest-btn').forEach((btn) => {
    btn.onclick = () => sendChatMessage(btn.dataset.prompt);
  });

  const input = $('chatInput');
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      $('chatForm').requestSubmit();
    }
  });

  $('chatForm').onsubmit = (e) => {
    e.preventDefault();
    const val = input.value;
    input.value = '';
    input.style.height = 'auto';
    sendChatMessage(val);
  };

  $('askHolidaysBtn').onclick = () => {
    showView('chat');
    sendChatMessage('Show holidays and working days for this month');
  };

  $('leaveApplyForm').onsubmit = handleCheckEligibility;
  $('applyResetBtn').onclick = () => {
    $('leaveApplyForm').reset();
    initApplyDefaults();
    $('applyPreviewCard').innerHTML = `
      <div class="empty-preview">
        <i data-lucide="calendar-check"></i>
        <h3>Working-Day &amp; Eligibility Preview</h3>
        <p class="muted">Select a leave type and date range, then click <strong>Check Eligibility</strong> to calculate working days, weekend/holiday exclusions, and balance impact.</p>
      </div>`;
    refreshIcons();
  };

  $('requestsSearchInput').oninput = (e) => {
    state.requestSearch = e.target.value;
    renderHistoryTable();
  };
  $('requestsFilterPills').querySelectorAll('.filter-pill').forEach((pill) => {
    pill.onclick = () => {
      state.requestFilter = pill.dataset.status;
      $('requestsFilterPills').querySelectorAll('.filter-pill').forEach((p) => p.classList.toggle('active', p === pill));
      renderHistoryTable();
    };
  });

  $('policySearchBtn').onclick = searchPolicies;
  $('policyBackBtn').onclick = () => {
    $('policyQuery').value = '';
    renderPolicyCategories(state.policySections);
  };
  $('policyQuery').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      searchPolicies();
    }
  });
}

document.addEventListener('DOMContentLoaded', async () => {
  if (localStorage.getItem('leaveSidebarCollapsed') === '1') {
    $('workspaceRoot').classList.add('sidebar-collapsed');
  }
  loadStoredConversations();
  bindEvents();
  refreshIcons();

  await Promise.all([loadHealth(), loadEmployees()]);

  const existing = Object.values(state.conversations).filter((c) => c.employeeId === state.employeeId);
  if (existing.length) {
    state.activeSessionId = existing[existing.length - 1].id;
    renderChatHistory();
    renderActiveConversation();
  } else {
    startNewConversation();
  }
});
