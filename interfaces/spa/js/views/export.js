document.addEventListener('alpine:init', () => {
  Alpine.data('exportView', () => ({
    versions: [], label: '', diffA: null, diffB: null, diff: '', diffed: false, outline: [], picked: {},
    init() { this.$watch('$store.app.route', r => { if (r==='/export') this.load(); }); if (this.$store.app.route==='/export') this.load(); },
    async load() {
      try {
        this.versions = await API.req('GET','/api/versions');
        this.outline = await API.req('GET','/api/outline');
        this.picked = {}; this.outline.forEach(o => this.picked[o.id] = true);
        // Default the diff selectors to the two most recent versions.
        if (this.versions.length >= 2) {
          this.diffA = this.versions[this.versions.length - 2].version;
          this.diffB = this.versions[this.versions.length - 1].version;
        } else { this.diffA = this.diffB = null; }
        this.diff = ''; this.diffed = false;
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async makeVersion() { try { await API.req('POST','/api/versions', {label:this.label}); this.label=''; this.$store.app.notify('success','Version saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    _download(blob, name) {
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a'); a.href = url; a.download = name; a.click(); URL.revokeObjectURL(url);
    },
    async _fetchBlob(path, fallbackName) {
      const res = await fetch(path, {headers:{'X-API-Token': this.$store.app.token}});
      if (res.status === 401) { this.$store.app.setToken(''); throw new Error('Unauthorized'); }
      if (!res.ok) { let d; try { d=(await res.json()).detail; } catch(_){} throw new Error(d || ('Download failed ('+res.status+')')); }
      return res.blob();
    },
    async downloadDocx() {
      try {
        const ids = this.outline.filter(o => this.picked[o.id]).map(o => o.id);
        const all = ids.length === this.outline.length;
        const res = await fetch('/api/export/docx', {method:'POST', headers:{'X-API-Token': this.$store.app.token, 'Content-Type':'application/json'}, body: all ? null : JSON.stringify({section_ids: ids})});
        if (res.status === 401) { this.$store.app.setToken(''); throw new Error('Unauthorized'); }
        if (!res.ok) { let d; try { d=(await res.json()).detail; } catch(_){} throw new Error(d || ('Export failed ('+res.status+')')); }
        this._download(await res.blob(), 'paper.docx');
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async downloadVersion(v) {
      try { this._download(await this._fetchBlob(`/api/versions/${v.version}/download`), v.filename); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async delVersion(v) {
      if (!confirm(`Delete version ${v.version} (${v.label})?`)) return;
      try { await API.req('DELETE', `/api/versions/${v.version}`); this.$store.app.notify('success','Version deleted'); this.load(); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async showDiff() {
      if (this.diffA == null || this.diffB == null) return;
      if (this.diffA === this.diffB) { this.$store.app.notify('error','Pick two different versions'); return; }
      try {
        const r = await API.req('GET',`/api/versions/diff?a=${this.diffA}&b=${this.diffB}`);
        this.diff = r.diff; this.diffed = true;
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    // Split a unified diff into classed lines for readable rendering.
    diffLines() {
      if (!this.diff) return [];
      return this.diff.split('\n').map(line => {
        let cls = 'diff-ctx';
        if (line.startsWith('+++') || line.startsWith('---')) cls = 'diff-file';
        else if (line.startsWith('@@')) cls = 'diff-hunk';
        else if (line.startsWith('+')) cls = 'diff-add';
        else if (line.startsWith('-')) cls = 'diff-del';
        return { cls, text: line };
      });
    },
  }));
});
