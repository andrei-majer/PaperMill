document.addEventListener('alpine:init', () => {
  Alpine.data('settingsView', () => ({
    settings: {}, secretKeys: ['anthropic_api_key','openai_api_key','openrouter_api_key','embedding_api_key','api_token'],
    secretEdits: {},
    providers: ['ollama','claude','openai','openrouter','lmstudio'],
    embeddingProviders: ['local','ollama','openai'],
    groups: ['Providers & models','API keys','Export & server','Other'],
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
    groupKeys(g) { return Object.keys(this.settings).filter(k => this.group(k)===g); },
    async load() { try { this.settings = await API.req('GET','/api/settings'); for (const k of this.secretKeys) { if (k in this.settings && this.settings[k] !== 'set') this.settings[k] = 'unset'; } this.secretEdits={}; } catch(e){ this.$store.app.notify('error', e.message); } },
    async save() {
      const payload = {};
      for (const [k,v] of Object.entries(this.settings)) { if (!this.isSecret(k)) payload[k] = v; }
      for (const [k,v] of Object.entries(this.secretEdits)) { if (v) payload[k] = v; }
      try { await API.req('PUT','/api/settings', payload); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
