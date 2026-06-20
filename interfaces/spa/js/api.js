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
