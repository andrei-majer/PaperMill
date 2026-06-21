document.addEventListener('alpine:init', () => {
  Alpine.data('chatView', () => ({
    messages: [], input: '', mode: 'vector', streaming: false, chunks: [], _abort: null, scopeCount: 0,
    async init() {
      try { this.messages = JSON.parse(localStorage.getItem('papermill_chat') || '[]'); } catch(_){}
      this.$watch('messages', () => localStorage.setItem('papermill_chat', JSON.stringify(this.messages)));
      try { this.scopeCount = (await API.req('GET','/api/paper-sources')).sources.length; } catch(_){}
    },
    clearChat() { this.messages = []; localStorage.removeItem('papermill_chat'); },
    send() {
      const q = this.input.trim(); if (!q || this.streaming) return;
      this.messages.push({role:'user', text:q});
      this.messages.push({role:'assistant', text:''});
      const idx = this.messages.length - 1;
      this.input=''; this.streaming=true; this._abort = new AbortController();
      API.streamTokens('/api/chat', {question:q, mode:this.mode}, {
        signal: this._abort.signal,
        onToken: t => { this.messages[idx].text += t; },
        onDone: () => { this.streaming=false; },
        onError: m => { this.streaming=false; this.$store.app.notify('error', m); },
      });
    },
    stop() { if (this._abort) this._abort.abort(); this.streaming=false; },
    async inspect() {
      const q = this.input.trim(); if (!q) return;
      this.chunks = [];
      try { this.chunks = await API.req('POST','/api/retrieve', {query:q, mode:this.mode}); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
