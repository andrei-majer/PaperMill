document.addEventListener('alpine:init', () => {
  Alpine.data('chatView', () => ({
    messages: [], input: '', mode: 'vector', streaming: false, chunks: [], _abort: null,
    scopeCount: 0, showChunks: false,
    activity: API.activityTracker(),
    modes: [{v:'vector', l:'Vector'}, {v:'tree', l:'Tree'}, {v:'wiki', l:'Wiki'}],
    suggestions: [
      'Summarize the key findings across my sources.',
      'What are the main points of disagreement between the sources?',
      'List the most important definitions and who introduced them.',
    ],
    async init() {
      try { this.messages = JSON.parse(localStorage.getItem('papermill_chat') || '[]'); } catch(_){}
      this.$watch('messages', () => localStorage.setItem('papermill_chat', JSON.stringify(this.messages)));
      try { this.scopeCount = (await API.req('GET','/api/paper-sources')).sources.length; } catch(_){}
      this._icons(); this._scroll();
    },
    _icons() { this.$nextTick(() => { if (window.lucide) lucide.createIcons(); }); },
    _scroll() { this.$nextTick(() => { const l = this.$refs.log; if (l) l.scrollTop = l.scrollHeight; }); },
    autosize(e) { const t = e.target; t.style.height = 'auto'; t.style.height = Math.min(t.scrollHeight, 160) + 'px'; },
    onEnter(e) { if (!e.shiftKey) { e.preventDefault(); this.send(); } },
    ask(q) { this.input = q; this.send(); },
    clearChat() { this.messages = []; localStorage.removeItem('papermill_chat'); this.chunks = []; },
    send() {
      const q = this.input.trim(); if (!q || this.streaming) return;
      this.messages.push({role:'user', text:q});
      this.messages.push({role:'assistant', text:''});
      const idx = this.messages.length - 1;
      this.input=''; this.streaming=true; this._abort = new AbortController();
      if (this.$refs.input) this.$refs.input.style.height = 'auto';
      this._icons(); this._scroll();
      this.activity.start();
      API.streamTokens('/api/chat', {question:q, mode:this.mode}, {
        signal: this._abort.signal,
        onToken: t => { this.activity.token(); this.messages[idx].text += t; this._scroll(); },
        onActivity: a => this.activity.update(a),
        onDone: (meta) => { this.streaming=false; this.activity.stop(); if (meta) this.messages[idx].meta = meta; this._icons(); },
        onError: m => { this.streaming=false; this.activity.stop(); this.$store.app.notify('error', m); },
      });
    },
    stop() { if (this._abort) this._abort.abort(); this.streaming=false; this.activity.stop(); },
    async inspect() {
      const q = this.input.trim();
      if (!q) { this.$store.app.notify('error', 'Type a question to inspect its retrieval'); return; }
      this.showChunks = true; this._icons();
      try { this.chunks = await API.req('POST','/api/retrieve', {query:q, mode:this.mode}); this._icons(); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    closeChunks() { this.showChunks = false; },
  }));
});
