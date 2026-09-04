document.addEventListener('alpine:init', () => {
  Alpine.data('chatView', () => ({
    messages: [], input: '', mode: 'vector', streaming: false, chunks: [], _abort: null,
    scopeCount: 0, showChunks: false,
    activity: API.activityTracker(),
    // One entry per retrieval mode: what to ask it, what kind of answer comes back,
    // and example questions (shown as the empty-state suggestions for that mode).
    modes: [
      {v:'vector', l:'Vector',
       ask: 'Precise questions — a fact, a number, a definition, a deadline.',
       answer: 'Built from the 8 passages most similar to your wording, across all documents. Fast; can miss things phrased differently.',
       examples: [
         'What fines can be imposed under the CRA?',
         'What are the reporting deadlines for actively exploited vulnerabilities?',
         'Define "product with digital elements".',
       ]},
      {v:'tree', l:'Tree',
       ask: 'Questions about one document\'s structure or a whole part of it — "what does chapter 3 cover", "summarize the whole document".',
       answer: 'The model reads the document\'s section map, picks the relevant sections and answers from their full text. Slower; needs a tree index (Sources → Build tree).',
       examples: [
         'Summarize the whole document.',
         'What must the technical documentation contain?',
         'Which products count as critical products under Annex IV?',
       ]},
      {v:'wiki', l:'Wiki',
       ask: 'Concept-level questions across documents — what the sources say about X, and where they disagree.',
       answer: 'Answers from compiled concept pages that merge every source\'s claims, backed by page-anchored quotes. Needs a compiled wiki (Wiki → Compile).',
       examples: [
         'How long must the support period be, and do the sources differ?',
         'What is a substantial modification?',
         'Where do the guidance and the regulation disagree?',
       ]},
    ],
    modeInfo() { return this.modes.find(m => m.v === this.mode) || this.modes[0]; },
    // Footer under each answer: "Wiki · 3 excerpts · openai/deepseek-v4-flash · 237 tok/s · 717 tokens".
    // Older saved messages have no mode — they just show the model part.
    metaLine(meta) {
      const parts = [];
      if (meta.mode) {
        const m = this.modes.find(x => x.v === meta.mode);
        parts.push((m ? m.l : meta.mode) + (meta.chunks != null ? ' · ' + meta.chunks + (meta.chunks === 1 ? ' excerpt' : ' excerpts') : ''));
      }
      parts.push(meta.model);
      if (meta.tps) parts.push(meta.tps + ' tok/s');
      if (meta.tokens) parts.push(meta.tokens + ' tokens');
      return parts.join(' · ');
    },
    get suggestions() { return this.modeInfo().examples; },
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
