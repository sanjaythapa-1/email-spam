/* ==========================================================================
   MailGuard - frontend logic
   Plain JavaScript. No libraries.

   The verdict and the confidence always come from the Flask backend, which
   runs the pickled TF-IDF vectorizer + classifier:

       POST /predict         {"message": "..."}    -> one result
       POST /predict_batch   {"messages": [...]}   -> one result per message

   The only thing computed in the browser is the small list of "signal" tags
   shown under a result. Those are descriptive keyword hints for the reader,
   NOT the model's reasoning, and they never influence the verdict.
   ========================================================================== */

// ── NAV ──────────────────────────────────────────────────────────────────
function navigate(to) {
  const pages = document.querySelectorAll('.page');
  pages.forEach(p => {
    p.classList.remove('visible');
    setTimeout(() => {
      p.classList.remove('active');
      if (p.id === 'page-' + to) {
        p.classList.add('active');
        requestAnimationFrame(() => requestAnimationFrame(() => p.classList.add('visible')));
      }
    }, 200);
  });
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// trigger initial visible on home
requestAnimationFrame(() => requestAnimationFrame(() => {
  document.getElementById('page-home').classList.add('visible');
}));

// ── BACKEND CALLS ────────────────────────────────────────────────────────

/**
 * POST JSON and return the decoded reply.
 *
 * Throws an Error carrying a message that is safe to show the user, whether
 * the failure was the network, an unreadable body, or a 4xx/5xx from Flask.
 */
async function postJson(url, payload) {
  let response;
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  } catch (networkError) {
    // fetch() itself failed: server not running, connection dropped, offline.
    throw new Error('Could not reach the server. Check that the app is running.');
  }

  let data;
  try {
    data = await response.json();
  } catch (parseError) {
    // The server answered with something that is not JSON (e.g. a crash page).
    throw new Error('The server sent a response we could not read.');
  }

  if (!response.ok) {
    throw new Error((data && data.error) || 'Something went wrong on the server.');
  }
  return data;
}

/**
 * Turn one backend reply into the shape the UI renders:
 *   { label: 'spam' | 'ham', confidence: 0-100 | null, signals: [string] }
 */
function toResult(text, item) {
  if (!item || typeof item.prediction !== 'string') {
    throw new Error('The server did not return a prediction.');
  }
  const label = item.prediction === 'Spam' ? 'spam' : 'ham';
  // The backend sends a 0-1 probability; the UI shows whole percents. A model
  // without predict_proba would omit it, hence the null.
  const confidence = typeof item.confidence === 'number'
    ? Math.round(item.confidence * 100)
    : null;
  return { label, confidence, signals: detectSignals(text, label) };
}

/** Classify a single message. */
async function classifyOne(text) {
  return toResult(text, await postJson('/predict', { message: text }));
}

/** Classify many messages in one request; results come back in input order. */
async function classifyMany(messages) {
  const data = await postJson('/predict_batch', { messages: messages });
  if (!data || !Array.isArray(data.results) || data.results.length !== messages.length) {
    throw new Error('The server did not return one result per message.');
  }
  return data.results.map((item, i) => toResult(messages[i], item));
}

/** Confidence for display: "93%", or a dash when the model gave none. */
function confidenceText(confidence) {
  return confidence === null ? '—' : confidence + '%';
}

// ── SINGLE ───────────────────────────────────────────────────────────────
let singleResult = null;

function onSingleInput() {
  const ta = document.getElementById('single-input');
  const count = ta.value.length;
  const countEl = document.getElementById('single-count');
  const clearEl = document.getElementById('single-clear');
  const errorEl = document.getElementById('single-error');
  countEl.textContent = count.toLocaleString() + ' chars';
  countEl.className = 'char-count' + (count > 0 ? ' has-text' : '');
  clearEl.className = 'clear-btn' + (count > 0 ? ' visible' : '');
  if (count > 0) errorEl.classList.remove('show');
  ta.className = count > 0 ? '' : ta.className;
}

function onSingleKey(e) {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    analyzeSingle();
  }
}

function clearSingle() {
  document.getElementById('single-input').value = '';
  document.getElementById('single-result').classList.remove('show', 'spam', 'ham');
  onSingleInput();
  document.getElementById('single-input').focus();
  singleResult = null;
}

async function analyzeSingle() {
  const ta = document.getElementById('single-input');
  const text = ta.value.trim();
  if (!text) {
    ta.classList.add('error');
    document.getElementById('single-error').classList.add('show');
    ta.focus();
    ta.addEventListener('input', () => ta.classList.remove('error'), { once: true });
    return;
  }
  const btn = document.getElementById('single-btn');
  btn.classList.add('loading');
  btn.disabled = true;
  document.getElementById('single-result').classList.remove('show');

  try {
    const result = await classifyOne(text);
    singleResult = result;
    showSingleResult(result);
  } catch (err) {
    // Server or network problem: leave the result card hidden and say why.
    toast(err.message);
  } finally {
    // Always give the button back, success or failure.
    btn.classList.remove('loading');
    btn.disabled = false;
  }
}

function showSingleResult(r) {
  const card = document.getElementById('single-result');
  const icon = document.getElementById('result-icon');
  const verdict = document.getElementById('result-verdict');
  const sub = document.getElementById('result-sub');
  const confText = document.getElementById('result-confidence-text');
  const bar = document.getElementById('result-bar');
  const tags = document.getElementById('result-tags');

  card.className = 'result-card show ' + r.label;
  icon.textContent = r.label === 'spam' ? '⚠️' : '✅';
  verdict.textContent = r.label === 'spam' ? 'Spam Detected' : 'Legitimate Email (Ham)';
  sub.textContent = r.label === 'spam'
    ? 'This message shows characteristics of unsolicited email.'
    : 'This message appears to be a legitimate email.';
  confText.textContent = confidenceText(r.confidence);
  bar.style.width = '0%';
  requestAnimationFrame(() => requestAnimationFrame(() => {
    bar.style.width = (r.confidence === null ? 0 : r.confidence) + '%';
  }));
  tags.innerHTML = r.signals.map(s => `<span class="tag">${escapeHtml(s)}</span>`).join('');
  card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function copyResult() {
  if (!singleResult) return;
  const txt = `MailGuard Analysis\nVerdict: ${singleResult.label.toUpperCase()}\nConfidence: ${confidenceText(singleResult.confidence)}\nSignals: ${singleResult.signals.join(', ')}`;
  navigator.clipboard.writeText(txt).then(() => toast('Result copied to clipboard'));
}

// ── BATCH: JSON ARRAY INPUT ─────────────────────────────────────────────
function onBatchJsonInput() {
  const ta = document.getElementById('batch-json-input');
  const count = ta.value.length;
  document.getElementById('batch-json-count').textContent = count.toLocaleString() + ' chars';
  document.getElementById('batch-json-count').className = 'char-count' + (count > 0 ? ' has-text' : '');
  if (count > 0) {
    document.getElementById('batch-json-error').classList.remove('show');
    ta.classList.remove('error');
  }

  // live message count preview
  let n = 0;
  try {
    const parsed = JSON.parse(ta.value.trim());
    if (Array.isArray(parsed)) n = parsed.filter(s => typeof s === 'string' && s.trim()).length;
  } catch (e) { /* ignore while typing */ }
  document.getElementById('batch-count-label').textContent = n + ' message' + (n !== 1 ? 's' : '') + ' ready';
}

function onBatchJsonKey(e) {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    analyzeBatch();
  }
}

// Parses the textarea content of the form ["email text 1", "email text 2", ...]
function parseBatchArray() {
  const ta = document.getElementById('batch-json-input');
  const errorEl = document.getElementById('batch-json-error');
  const raw = ta.value.trim();

  const fail = () => {
    ta.classList.add('error');
    errorEl.classList.add('show');
    ta.focus();
    return null;
  };

  if (!raw) return fail();

  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    return fail();
  }

  if (!Array.isArray(parsed) || parsed.length === 0 || !parsed.every(item => typeof item === 'string')) {
    return fail();
  }

  ta.classList.remove('error');
  errorEl.classList.remove('show');

  const messages = parsed.filter(s => s.trim());
  if (messages.length === 0) return fail();

  // The backend caps a batch at 10 as well, so trim here and say so.
  const truncated = messages.slice(0, 10);
  if (truncated.length < messages.length) {
    toast('Only the first 10 messages will be analyzed');
  }
  return truncated;
}

// ── BATCH ANALYZE ────────────────────────────────────────────────────────
async function analyzeBatch() {
  const messages = parseBatchArray();
  if (!messages) return;

  const btn = document.getElementById('batch-btn');
  btn.classList.add('loading');
  btn.disabled = true;
  document.getElementById('batch-summary').classList.remove('show');
  document.getElementById('results-list-wrap').classList.remove('show');

  try {
    // One request for the whole batch: the backend vectorizes every message in
    // a single transform, which is why this is not a loop of /predict calls.
    const results = await classifyMany(messages);

    let spamCount = 0;
    let hamCount = 0;
    const orderedResults = results.map((r, i) => {
      if (r.label === 'spam') spamCount++;
      else hamCount++;
      return { text: messages[i], label: r.label, confidence: r.confidence };
    });

    document.getElementById('sum-total').textContent = orderedResults.length;
    document.getElementById('sum-spam').textContent = spamCount;
    document.getElementById('sum-ham').textContent = hamCount;
    document.getElementById('batch-summary').classList.add('show');
    renderResultsList(orderedResults);
    document.getElementById('batch-summary').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    toast(`Analysis complete: ${spamCount} spam, ${hamCount} ham`);
  } catch (err) {
    toast(err.message);
  } finally {
    btn.classList.remove('loading');
    btn.disabled = false;
  }
}

// Renders the simple ordered spam/ham list matching the input array order.
function renderResultsList(results) {
  const wrap = document.getElementById('results-list-wrap');
  const list = document.getElementById('results-list');
  list.innerHTML = results.map((r, i) => {
    const snippet = r.text.length > 60 ? r.text.slice(0, 60) + '…' : r.text;
    return `
      <div class="results-list-row ${r.label}">
        <span class="row-index">${i + 1}.</span>
        <span class="row-verdict">${r.label}</span>
        <span class="row-conf">${confidenceText(r.confidence)}</span>
        <span class="row-snippet">${escapeHtml(snippet)}</span>
      </div>
    `;
  }).join('');
  wrap.classList.add('show');
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// ── DISPLAY SIGNALS ──────────────────────────────────────────────────────
// Keyword hints shown as tags beside a result, purely to give the reader
// something concrete to look at. The model has already decided the verdict by
// the time this runs, and nothing here can change it.
function detectSignals(text, label) {
  const spamSignals = [
    { pattern: /free|winner|won|prize|claim|reward/i, tag: 'Prize/Free offer' },
    { pattern: /click here|click now|click below/i, tag: 'Suspicious CTA' },
    { pattern: /urgent|act now|limited time|expires/i, tag: 'Urgency tactics' },
    { pattern: /\$\$\$|100%|guaranteed|no risk/i, tag: 'Financial bait' },
    { pattern: /unsubscribe|opt.?out|remove from list/i, tag: 'Bulk mailer markers' },
    { pattern: /dear (friend|customer|user)|valued customer/i, tag: 'Generic salutation' },
    { pattern: /casino|lottery|jackpot|bet|gambl/i, tag: 'Gambling content' },
    { pattern: /viagra|cialis|medication|pharmacy|pills/i, tag: 'Pharmaceutical spam' },
    { pattern: /nigerian|inheritance|million dollar|bank transfer/i, tag: 'Advance-fee fraud' },
    { pattern: /password|verify your account|confirm identity|unusual activity/i, tag: 'Phishing attempt' },
    { pattern: /http:\/\/[^\s]+|bit\.ly|tinyurl/i, tag: 'Suspicious links' },
  ];

  const hamSignals = [
    { pattern: /meeting|schedule|agenda|calendar/i, tag: 'Work communication' },
    { pattern: /hi |hello |hey |dear [a-z]+,/i, tag: 'Personal greeting' },
    { pattern: /thank you|thanks|regards|sincerely/i, tag: 'Courteous tone' },
    { pattern: /invoice|receipt|order|delivery/i, tag: 'Transaction email' },
    { pattern: /github|jira|slack|figma|notion/i, tag: 'Work tools' },
    { pattern: /update|release|version|changelog/i, tag: 'Product update' },
    { pattern: /team|colleague|manager|project/i, tag: 'Team context' },
  ];

  const found = [];
  (label === 'spam' ? spamSignals : hamSignals).forEach(s => {
    if (s.pattern.test(text)) found.push(s.tag);
  });

  // Structural hints, only worth mentioning on a spam verdict.
  if (label === 'spam') {
    const capsRatio = (text.match(/[A-Z]/g) || []).length / Math.max(text.length, 1);
    if (capsRatio > 0.3) found.push('Excessive caps');
    if ((text.match(/!/g) || []).length > 2) found.push('Exclamation marks');
  }

  const signals = found.slice(0, 4);
  if (signals.length === 0) {
    signals.push(label === 'spam' ? 'General spam pattern' : 'Appears legitimate');
  }
  return signals;
}

// ── TOAST ─────────────────────────────────────────────────────────────────
function toast(msg) {
  const c = document.getElementById('toast-container');
  const t = document.createElement('div');
  t.className = 'toast';
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(() => {
    t.classList.add('out');
    setTimeout(() => t.remove(), 250);
  }, 2800);
}
