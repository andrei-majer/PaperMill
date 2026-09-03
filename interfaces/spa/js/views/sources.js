document.addEventListener('alpine:init', () => {
  Alpine.data('sourcesView', () => ({
    sources: [], staged: [], progress: null, paperSources: [],
    sortKey: 'type', sortDir: 'asc',  // default: group by type, then name
    init() { this.$watch('$store.app.route', r => { if (r==='/sources') this.load(); }); if (this.$store.app.route==='/sources') this.load(); },
    sortBy(key) {
      if (this.sortKey === key) { this.sortDir = this.sortDir === 'asc' ? 'desc' : 'asc'; }
      else { this.sortKey = key; this.sortDir = 'asc'; }
    },
    sortArrow(key) { return this.sortKey === key ? (this.sortDir === 'asc' ? '▲' : '▼') : ''; },
    sortedSources() {
      const dir = this.sortDir === 'asc' ? 1 : -1, key = this.sortKey;
      const val = (s) => {
        if (key === 'type') return (s.type || 'pdf');
        if (key === 'added') return s.added || '';
        if (key === 'tree') return s.tree_indexed ? 1 : 0;
        return s.name.toLowerCase();
      };
      return [...this.sources].sort((a, b) => {
        const av = val(a), bv = val(b);
        if (av < bv) return -1 * dir;
        if (av > bv) return 1 * dir;
        return a.name.toLowerCase().localeCompare(b.name.toLowerCase());  // stable tiebreak by name
      });
    },
    async load() {
      try {
        this.sources = await API.req('GET','/api/sources');
        this.paperSources = (await API.req('GET','/api/paper-sources')).sources;
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    inPaper(name) { return this.paperSources.includes(name); },
    async togglePaper(name) {
      const next = this.inPaper(name) ? this.paperSources.filter(n=>n!==name) : [...this.paperSources, name];
      try { this.paperSources = (await API.req('PUT','/api/paper-sources', {sources: next})).sources; }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async useAllSources() {
      try { this.paperSources = (await API.req('PUT','/api/paper-sources', {sources: []})).sources; }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    stage(fileList) { this.staged = Array.from(fileList); },
    _isPdf(f) { return f.type === 'application/pdf' || /\.pdf$/i.test(f.name); },
    _isImage(f) { return /^image\//.test(f.type) || /\.(png|jpe?g|gif|bmp|tiff?|webp)$/i.test(f.name); },
    async ingest() {
      if (!this.staged.length) return;
      const pdfs = this.staged.filter(f => this._isPdf(f));
      const imgs = this.staged.filter(f => this._isImage(f) && !this._isPdf(f));
      const other = this.staged.filter(f => !this._isPdf(f) && !this._isImage(f));
      if (other.length) this.$store.app.notify('error', 'Unsupported (skipped): ' + other.map(f => f.name).join(', '));
      this.staged = [];
      try {
        // PDFs → /ingest, images → /ingest-images (Florence-2 caption + OCR).
        if (pdfs.length) { const {job_id} = await API.upload('/api/sources/ingest', pdfs); this._track(job_id, 'Ingest PDFs', r => this._summarizeIngest(r)); }
        if (imgs.length) { const {job_id} = await API.upload('/api/sources/ingest-images', imgs); this._track(job_id, 'Ingest images', r => this._summarizeIngest(r)); }
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    // Ingest/reingest jobs return {filename: <chunk count> | "error: ..."}. Surface
    // per-file failures instead of always reporting blanket success.
    _summarizeIngest(result) {
      if (!result || typeof result !== 'object') return null;
      const entries = Object.entries(result);
      if (!entries.length) return null;
      const failed = entries.filter(([, v]) => typeof v === 'string' && v.toLowerCase().startsWith('error'));
      const ok = entries.length - failed.length;
      if (failed.length) {
        const detail = failed.map(([n, v]) => `${n}: ${String(v).replace(/^error:\s*/i, '')}`).join('; ');
        return { level: 'error', message: `${ok}/${entries.length} ingested — failed: ${detail}` };
      }
      const chunks = entries.reduce((s, [, v]) => s + (typeof v === 'number' ? v : 0), 0);
      return { level: 'success', message: `Ingested ${ok} file(s) · ${chunks} chunks` };
    },
    async reingest() { try { const {job_id} = await API.req('POST','/api/sources/reingest'); this._track(job_id,'Reingest', r => this._summarizeIngest(r)); } catch(e){ this.$store.app.notify('error', e.message); } },
    async buildTree(name) { try { const {job_id} = await API.req('POST','/api/sources/tree?name='+encodeURIComponent(name)); this._track(job_id,'Tree '+name); } catch(e){ this.$store.app.notify('error', e.message); } },
    async delTree(name) { try { await API.req('DELETE','/api/sources/tree?name='+encodeURIComponent(name)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    // Map-reduce whole-document summary — reads each tree section once, then combines them.
    // Chat (tree mode) uses the cached result automatically for whole-document-style questions.
    async summarize(name) {
      try { const {job_id} = await API.req('POST','/api/sources/summarize?name='+encodeURIComponent(name)); this._track(job_id, 'Summarize '+name, () => ({level:'success', message:'Document summary ready — Chat (tree mode) will use it for whole-document questions'})); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async del(name) { try { await API.req('DELETE','/api/sources?name='+encodeURIComponent(name)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    _track(jobId, label, summarize) {
      this.progress = {label, current:0, total:0, message:'starting'};
      API.streamJob(jobId, {
        onProgress: p => this.progress = {label, ...p},
        onDone: (result) => {
          this.progress = null;
          this.load();
          const summary = summarize ? summarize(result) : null;
          if (summary) this.$store.app.notify(summary.level, summary.message);
          else this.$store.app.notify('success', label+' complete');
        },
        onError: m => { this.progress = null; this.$store.app.notify('error', label+' failed: '+m); },
      });
    },
  }));
});
