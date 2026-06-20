document.addEventListener('alpine:init', () => {
  Alpine.data('settingsView', () => ({
    settings: {}, secretKeys: ['anthropic_api_key','openai_api_key','openrouter_api_key','embedding_api_key','api_token'],
    secretEdits: {},
    init() { this.$watch('$store.app.route', r => { if (r==='/settings') this.load(); }); if (this.$store.app.route==='/settings') this.load(); },
    isSecret(k) { return this.secretKeys.includes(k); },
    async load() { try { this.settings = await API.req('GET','/api/settings'); for (const k of this.secretKeys) { if (k in this.settings && this.settings[k] !== 'set') this.settings[k] = 'unset'; } this.secretEdits={}; } catch(e){ this.$store.app.notify('error', e.message); } },
    async save() {
      const payload = {};
      for (const [k,v] of Object.entries(this.settings)) { if (!this.isSecret(k)) payload[k] = v; }
      for (const [k,v] of Object.entries(this.secretEdits)) { if (v) payload[k] = v; }
      try { await API.req('PUT','/api/settings', payload); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
