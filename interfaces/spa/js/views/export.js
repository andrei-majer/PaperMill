document.addEventListener('alpine:init', () => {
  Alpine.data('exportView', () => ({
    versions: [], label: '', diffA: null, diffB: null, diff: '',
    init() { this.$watch('$store.app.route', r => { if (r==='/export') this.load(); }); if (this.$store.app.route==='/export') this.load(); },
    async load() { try { this.versions = await API.req('GET','/api/versions'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async makeVersion() { try { await API.req('POST','/api/versions', {label:this.label}); this.label=''; this.$store.app.notify('success','Version saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    async downloadDocx() {
      try {
        const res = await fetch('/api/export/docx', {method:'POST', headers:{'X-API-Token': this.$store.app.token}});
        if (res.status === 401) { this.$store.app.setToken(''); throw new Error('Unauthorized'); }
        if (!res.ok) { let detail; try { detail = (await res.json()).detail; } catch(_) {} throw new Error(detail || ('Export failed ('+res.status+')')); }
        const blob = await res.blob(); const url = URL.createObjectURL(blob);
        const a = document.createElement('a'); a.href=url; a.download='paper.docx'; a.click(); URL.revokeObjectURL(url);
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async showDiff() {
      if (this.diffA==null || this.diffB==null) return;
      try { const r = await API.req('GET',`/api/versions/diff?a=${this.diffA}&b=${this.diffB}`); this.diff = r.diff; } catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
