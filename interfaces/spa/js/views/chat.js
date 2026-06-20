document.addEventListener('alpine:init', () => {
  Alpine.data('chatView', () => ({
    messages: [], input: '', mode: 'vector', streaming: false, chunks: [],
    send() {
      const q = this.input.trim(); if (!q || this.streaming) return;
      this.messages.push({role:'user', text:q});
      this.messages.push({role:'assistant', text:''});
      const idx = this.messages.length - 1;
      this.input=''; this.streaming=true;
      API.streamTokens('/api/chat', {question:q, mode:this.mode}, {
        onToken: t => { this.messages[idx].text += t; },
        onDone: () => { this.streaming=false; },
        onError: m => { this.streaming=false; this.$store.app.notify('error', m); },
      });
    },
    async inspect() {
      const q = this.input.trim(); if (!q) return;
      this.chunks = [];
      try { this.chunks = await API.req('POST','/api/retrieve', {query:q, mode:this.mode}); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
