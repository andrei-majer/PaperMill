class ApiError extends Error {
  constructor(status, detail, report) { super(detail || ('HTTP '+status)); this.status=status; this.detail=detail; this.report=report; }
}
window.ApiError = ApiError;

function _token() { return window.Alpine ? Alpine.store('app').token : ''; }

function _headers(json=true) {
  const h = {'X-API-Token': _token()};
  if (json) h['Content-Type'] = 'application/json';
  return h;
}

async function _handle(res) {
  if (res.status === 401) { res.body && res.body.cancel(); if (window.Alpine) Alpine.store('app').setToken(''); throw new ApiError(401, 'Unauthorized'); }
  const ct = res.headers.get('content-type') || '';
  const data = ct.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) throw new ApiError(res.status, (data && data.detail) || String(data), data && data.report);
  return data;
}

window.API = {
  ApiError,
  async req(method, path, body) {
    const res = await fetch(path, {method, headers: _headers(!!body), body: body ? JSON.stringify(body) : undefined});
    return _handle(res);
  },
  async upload(path, files) {
    const fd = new FormData();
    for (const f of files) fd.append('files', f);
    const res = await fetch(path, {method:'POST', headers:{'X-API-Token': _token()}, body: fd});
    return _handle(res);
  },
};

(function() {
  function parseSSEBuffer(buffer) {
    const events = [];
    let idx;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const raw = buffer.slice(0, idx); buffer = buffer.slice(idx + 2);
      let ev = 'message', data = '';
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) ev = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      }
      let parsed = data;
      try { parsed = JSON.parse(data); } catch (_) {}
      events.push({event: ev, data: parsed});
    }
    return {events, rest: buffer};
  }
  window.API.parseSSEBuffer = parseSSEBuffer;

  async function _consume(res, handlers) {
    if (res.status === 401) { Alpine.store('app').setToken(''); throw new ApiError(401, 'Unauthorized'); }
    if (!res.ok) { let d; try { d = await res.json(); } catch(_) {} throw new ApiError(res.status, (d&&d.detail)||('HTTP '+res.status), d&&d.report); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      const {events, rest} = parseSSEBuffer(buf); buf = rest;
      for (const e of events) handlers(e);
    }
  }

  window.API.streamTokens = async function(path, body, {onToken, onDone, onError, signal} = {}) {
    try {
      const res = await fetch(path, {method:'POST', headers:_sseHeaders(), body: JSON.stringify(body), signal});
      await _consume(res, (e) => {
        if (e.event === 'token' && onToken) onToken(e.data.t || '');
        else if (e.event === 'done' && onDone) onDone(e.data);
        else if (e.event === 'error' && onError) onError(e.data && e.data.message);
      });
    } catch (err) { if (err.name !== 'AbortError' && onError) onError(err.detail || err.message); }
  };

  window.API.streamJob = async function(jobId, {onProgress, onDone, onError} = {}) {
    try {
      const res = await fetch(`/api/jobs/${jobId}/events`, {headers:_sseHeaders()});
      await _consume(res, (e) => {
        if (e.event === 'progress' && onProgress) onProgress(e.data);
        else if (e.event === 'done' && onDone) onDone(e.data && e.data.result);
        else if (e.event === 'error' && onError) onError(typeof e.data==='string'?e.data:(e.data&&e.data.message));
      });
    } catch (err) { if (onError) onError(err.detail || err.message); }
  };

  function _sseHeaders() { return {'X-API-Token': Alpine.store('app').token, 'Content-Type':'application/json'}; }
})();
