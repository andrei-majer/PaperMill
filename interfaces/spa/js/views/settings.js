document.addEventListener('alpine:init', () => {
  Alpine.data('settingsView', () => ({
    settings: {}, secretKeys: ['anthropic_api_key','openai_api_key','openrouter_api_key','embedding_api_key','api_token'],
    secretEdits: {},
    providers: ['ollama','claude','openai','openrouter','lmstudio'],
    embeddingProviders: ['local','ollama','openai'],
    descriptions: {
      'paper_title': 'The title of your academic paper, used for outlines and exported document headers.',
      'llm_provider': 'The LLM provider for drafting and polishing text (Ollama, Claude, OpenAI, etc.).',
      'openai_base_url': 'Custom endpoint URL if using an OpenAI-compatible API (e.g., DeepSeek, LM Studio).',
      'openai_draft_model': 'The model name used for drafting when LLM provider is OpenAI (e.g., gpt-4o-mini).',
      'openai_polish_model': 'The model name used for polishing/rewriting when LLM provider is OpenAI (e.g., gpt-4o).',
      'embedding_provider': 'Source for vector embeddings. "local" uses Jina v3 on your local GPU/CPU.',
      'embedding_model': 'The model used for creating vector embeddings (e.g., jinaai/jina-embeddings-v3).',
      'embedding_dim': 'Vector dimensionality of the embedding model (e.g., 1024 for Jina v3).',
      'last_embedding_model': 'The last embedding model used (changing this requires re-ingesting your documents).',
      'anthropic_api_key': 'API key for Anthropic Claude models.',
      'openai_api_key': 'API key for OpenAI models (or custom compatible endpoints).',
      'openrouter_api_key': 'API key for OpenRouter service.',
      'embedding_api_key': 'API key for external embedding APIs (if not local/ollama).',
      'wiki_auto_compile': 'Automatically compile research concepts and facts into the local Wiki.',
      'wiki_compile_model_role': 'Which model configuration to use for compiling the Wiki (draft or polish).',
      'wiki_min_sources': 'Minimum number of unique document sources required to canonicalize a Wiki concept.',
      'docx_font': 'Font family used in exported Word (.docx) documents (e.g., Times New Roman).',
      'docx_font_size': 'Font size in points for body text in exported Word documents.',
      'docx_line_spacing': 'Line spacing multiplier for exported Word documents (e.g., 1.5, 2.0).',
      'docx_margin_inches': 'Page margin size in inches for exported Word documents.',
      'api_host': 'IP address the FastAPI backend binds to (0.0.0.0 listens on all interfaces).',
      'api_port': 'Network port the FastAPI backend runs on.',
      'api_token': 'Token used to authenticate the frontend SPA with the API backend.'
    },
    groupIcons: {
      'General Settings': 'settings',
      'Language Models (LLM)': 'brain',
      'Embeddings': 'database',
      'API Keys': 'key',
      'Wiki Compilation': 'book-open',
      'Document Export': 'file-text',
      'Server & Security': 'server',
      'Other': 'help-circle'
    },
    groups: [
      'General Settings',
      'Language Models (LLM)',
      'Embeddings',
      'API Keys',
      'Wiki Compilation',
      'Document Export',
      'Server & Security',
      'Other'
    ],
    // Structured data managed in their own views (Writing outline, Sources scoping).
    // They are arrays/objects and must NOT render as flat text inputs ([object Object]).
    hiddenKeys: ['paper_outline','paper_sources'],
    init() { this.$watch('$store.app.route', r => { if (r==='/settings') this.load(); }); if (this.$store.app.route==='/settings') this.load(); },
    isSecret(k) { return this.secretKeys.includes(k); },
    isProvider(k) { return k==='llm_provider' || k==='embedding_provider'; },
    providerOptions(key) { return key === 'embedding_provider' ? this.embeddingProviders : this.providers; },
    label(k) { return k.replace(/_/g,' ').replace(/\b\w/g, c=>c.toUpperCase()); },
    group(k) {
      if (k === 'paper_title') return 'General Settings';
      if (k === 'llm_provider' || k.startsWith('openai_')) return 'Language Models (LLM)';
      if (k.startsWith('embedding_') && k !== 'embedding_api_key') return 'Embeddings';
      if (k === 'last_embedding_model') return 'Embeddings';
      if (k.endsWith('_api_key')) return 'API Keys';
      if (k.startsWith('wiki_')) return 'Wiki Compilation';
      if (k.startsWith('docx_')) return 'Document Export';
      if (k.startsWith('api_')) return 'Server & Security';
      return 'Other';
    },
    // Explicit read order within each group — mirrors how the fields relate
    // (provider selector → its models → keys in the same order; embeddings
    // as their own sub-block). Anything not listed sorts alphabetically after.
    keyOrder: [
      'paper_title',
      'llm_provider', 'openai_base_url', 'openai_draft_model', 'openai_polish_model',
      'embedding_provider', 'embedding_model', 'embedding_dim', 'last_embedding_model',
      'anthropic_api_key', 'openai_api_key', 'openrouter_api_key', 'embedding_api_key',
      'wiki_auto_compile', 'wiki_compile_model_role', 'wiki_min_sources',
      'docx_font', 'docx_font_size', 'docx_line_spacing', 'docx_margin_inches',
      'api_host', 'api_port', 'api_token'
    ],
    groupKeys(g) {
      return Object.keys(this.settings).filter(k =>
        this.group(k)===g &&
        !this.hiddenKeys.includes(k) &&
        (this.isSecret(k) || typeof this.settings[k] !== 'object' || this.settings[k] === null)
      ).sort((a, b) => {
        const ia = this.keyOrder.indexOf(a), ib = this.keyOrder.indexOf(b);
        if (ia === -1 && ib === -1) return a.localeCompare(b);
        if (ia === -1) return 1;
        if (ib === -1) return -1;
        return ia - ib;
      });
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
