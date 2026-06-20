document.addEventListener('alpine:init', () => {
  Alpine.data('writingView', () => ({
    sections: [], current: null, text: '', instructions: '', preview: false, streaming: false, _abort: null,
    init() { this.$watch('$store.app.route', r => { if (r==='/write') this.load(); }); if (this.$store.app.route==='/write') this.load(); },
    async load() { try { this.sections = await API.req('GET','/api/sections'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async select(id) {
      this.current = id;
      try { const sec = await API.req('GET','/api/sections/'+id); this.text = sec.text || ''; }
      catch(e) { if (e.status===404) this.text=''; else this.$store.app.notify('error', e.message); }
    },
    _stream(path) {
      if (!this.current) { this.$store.app.notify('error','Select a section first'); return; }
      this.streaming = true; this.text = ''; this._abort = new AbortController();
      API.streamTokens(path, {section_id: this.current, instructions: this.instructions}, {
        signal: this._abort.signal,
        onToken: t => this.text += t,
        onDone: payload => { this.streaming=false; if (payload && payload.text) this.text = payload.text; this.$store.app.notify('success','Done'); this.load(); },
        onError: m => { this.streaming=false; this.$store.app.notify('error', m); },
      });
    },
    wordCount() { return this.text.trim() ? this.text.trim().split(/\s+/).length : 0; },
    targetWords() { const s = this.sections.find(x => x.id === this.current); return s ? (s.target_words || 0) : 0; },
    togglePreview() { this.preview = !this.preview; },
    draft() { this._stream('/api/draft'); },
    rewrite() { this._stream('/api/rewrite'); },
    abort() { if (this._abort) this._abort.abort(); this.streaming=false; },
    async save() { if (!this.current) { this.$store.app.notify('error','Select a section first'); return; } try { await API.req('PUT','/api/sections/'+this.current, {text: this.text}); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
