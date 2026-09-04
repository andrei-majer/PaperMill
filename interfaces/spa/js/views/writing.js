document.addEventListener('alpine:init', () => {
  Alpine.data('writingView', () => ({
    sections: [], current: null, text: '', instructions: '', preview: false, streaming: false, _abort: null,
    editingOutline: false, draftOutline: [],
    activity: API.activityTracker(),
    init() { this.$watch('$store.app.route', r => { if (r==='/write') this.load(); }); if (this.$store.app.route==='/write') this.load(); },
    async load() { try { this.sections = await API.req('GET','/api/sections'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async select(id) {
      this.current = id;
      try { const sec = await API.req('GET','/api/sections/'+id); this.text = sec.text || ''; }
      catch(e) { if (e.status===404) this.text=''; else this.$store.app.notify('error', e.message); }
      // Show rendered markdown by default when the section already has content;
      // empty sections open straight into the editor.
      this.preview = !!this.text.trim();
    },
    _stream(path) {
      if (!this.current) { this.$store.app.notify('error','Select a section first'); return; }
      if (this.text.trim() && !confirm('Replace the current draft of this section?')) return;
      this.streaming = true; this.preview = false; this.text = ''; this._abort = new AbortController();
      this.activity.start();
      API.streamTokens(path, {section_id: this.current, instructions: this.instructions}, {
        signal: this._abort.signal,
        onToken: t => { this.activity.token(); this.text += t; },
        onActivity: a => this.activity.update(a),
        onDone: payload => { this.streaming=false; this.activity.stop(); if (payload && payload.text) this.text = payload.text; this.$store.app.notify('success','Done'); this.load(); },
        onError: m => { this.streaming=false; this.activity.stop(); this.$store.app.notify('error', m); },
      });
    },
    async loadOutline() {
      try { this.draftOutline = (await API.req('GET','/api/outline')).map(o => ({...o})); this.editingOutline = true; }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    addRow() { this.draftOutline.push({id:'', title:'New section', words:500}); },
    removeRow(i) { this.draftOutline.splice(i, 1); },
    moveRow(i, d) { const j=i+d; if (j<0||j>=this.draftOutline.length) return; const a=this.draftOutline; [a[i],a[j]]=[a[j],a[i]]; },
    async saveOutline() {
      try {
        await API.req('PUT','/api/outline', {outline: this.draftOutline});
        this.editingOutline = false; this.$store.app.notify('success','Outline saved'); this.load();
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    wordCount() { return this.text.trim() ? this.text.trim().split(/\s+/).length : 0; },
    targetWords() { const s = this.sections.find(x => x.id === this.current); return s ? (s.target_words || 0) : 0; },
    togglePreview() { this.preview = !this.preview; },
    draft() { this._stream('/api/draft'); },
    rewrite() { this._stream('/api/rewrite'); },
    abort() { if (this._abort) this._abort.abort(); this.streaming=false; this.activity.stop(); },
    async save() { if (!this.current) { this.$store.app.notify('error','Select a section first'); return; } try { await API.req('PUT','/api/sections/'+this.current, {text: this.text}); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
