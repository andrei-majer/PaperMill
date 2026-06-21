document.addEventListener('alpine:init', () => {
  Alpine.data('settingsView', () => ({
    settings: {}, secretKeys: ['anthropic_api_key','openai_api_key','openrouter_api_key','embedding_api_key','api_token'],
    secretEdits: {},
    providers: ['ollama','claude','openai','openrouter','lmstudio'],
    embeddingProviders: ['local','ollama','openai'],
    groups: ['Providers & models','API keys','Export & server','Other'],
    // Structured data managed in their own views (Writing outline, Sources scoping).
    // They are arrays/objects and must NOT render as flat text inputs ([object Object]).
    hiddenKeys: ['paper_outline','paper_sources'],
    init() { this.$watch('$store.app.route', r => { if (r==='/settings') this.load(); }); if (this.$store.app.route==='/settings') this.load(); },
    isSecret(k) { return this.secretKeys.includes(k); },
    isProvider(k) { return k==='llm_provider' || k==='embedding_provider'; },
    providerOptions(key) { return key === 'embedding_provider' ? this.embeddingProviders : this.providers; },
    label(k) { return k.replace(/_/g,' ').replace(/\b\w/g, c=>c.toUpperCase()); },
    group(k) {
      if (this.isProvider(k) || k.endsWith('_model')) return 'Providers & models';
      if (this.secretKeys.includes(k)) return 'API keys';
      if (k.startsWith('docx_') || k.startsWith('api_')) return 'Export & server';
      return 'Other';
    },
    groupKeys(g) {
      return Object.keys(this.settings).filter(k =>
        this.group(k)===g &&
        !this.hiddenKeys.includes(k) &&
        (this.isSecret(k) || typeof this.settings[k] !== 'object' || this.settings[k] === null)
      );
    },
    async load() { try { this.settings = await API.req('GET','/api/settings'); for (const k of this.secretKeys) { if (k in this.settings && this.settings[k] !== 'set') this.settings[k] = 'unset'; } this.secretEdits={}; } catch(e){ this.$store.app.notify('error', e.message); } },
    async save() {
      const payload = {};
      for (const [k,v] of Object.entries(this.settings)) { if (!this.isSecret(k) && !this.hiddenKeys.includes(k)) payload[k] = v; }
      for (const [k,v] of Object.entries(this.secretEdits)) { if (v) payload[k] = v; }
      try { await API.req('PUT','/api/settings', payload); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); }
    },
    // ── Danger zone: complete content reset ──────────────────────────────
    resetOpen: false, resetPhrase: '', resetting: false,
    resetReady() { return this.resetPhrase === 'Reset Confirm'; },
    openReset() { this.resetPhrase = ''; this.resetOpen = true; },
    closeReset() { this.resetOpen = false; this.resetPhrase = ''; },
    async confirmReset() {
      if (!this.resetReady() || this.resetting) return;
      this.resetting = true;
      try {
        await API.req('POST','/api/reset', {confirm: this.resetPhrase});
        localStorage.removeItem('papermill_chat');  // server can't clear the browser-side chat
        this.$store.app.notify('success','PaperMill reset — all content cleared');
        this.closeReset();
        setTimeout(() => location.reload(), 600);
      } catch(e) {
        this.$store.app.notify('error', 'Reset failed: '+e.message);
      } finally {
        this.resetting = false;
      }
    },
  }));
});
