document.addEventListener('alpine:init', () => {
  Alpine.data('sourcesView', () => ({
    sources: [], staged: [], progress: null, paperSources: [],
    init() { this.$watch('$store.app.route', r => { if (r==='/sources') this.load(); }); if (this.$store.app.route==='/sources') this.load(); },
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
    async ingest() {
      if (!this.staged.length) return;
      try {
        const {job_id} = await API.upload('/api/sources/ingest', this.staged);
        this.staged = []; this._track(job_id, 'Ingest', r => this._summarizeIngest(r));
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
