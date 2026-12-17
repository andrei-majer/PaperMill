// Per-LLM-provider fields. Only the selected provider's fields render; the rest stay
// in `settings` and are still sent on save, so switching providers loses nothing.
// ollama_url is deliberately NOT here: the content scanner and Ollama embeddings use
// it whatever the LLM provider is, so it is always shown.
const SETTINGS_PROVIDER_FIELDS = {
  ollama:     ['ollama_draft_model', 'ollama_polish_model', 'ollama_context_tokens', 'ollama_thinking'],
  claude:     ['anthropic_api_key'],
  openai:     ['openai_base_url', 'openai_draft_model', 'openai_polish_model', 'openai_api_key'],
  openrouter: ['openrouter_draft_model', 'openrouter_polish_model', 'openrouter_api_key'],
  lmstudio:   ['lmstudio_url', 'lmstudio_draft_model', 'lmstudio_polish_model', 'lmstudio_context_tokens'],
};
const SETTINGS_ALL_PROVIDER_FIELDS = Object.values(SETTINGS_PROVIDER_FIELDS).flat();

document.addEventListener('alpine:init', () => {
  Alpine.data('settingsView', () => ({
    settings: {}, secretKeys: ['anthropic_api_key','openai_api_key','openrouter_api_key','embedding_api_key','api_token'],
    secretEdits: {},
    providers: ['ollama','claude','openai','openrouter','lmstudio'],
    embeddingProviders: ['local','ollama','openai'],
    descriptions: {
      'paper_title': 'The title of your academic paper, used for outlines and exported document headers.',
      'llm_provider': 'Which service generates text for drafting, polishing, chat and tree indexes. Only the settings for the selected provider are shown below.',
      'openai_base_url': 'Endpoint URL. Leave empty for api.openai.com, or set any OpenAI-compatible API such as DeepSeek.',
      'openai_draft_model': 'Model for drafting and chat (fast, cheaper), e.g. gpt-5.4-mini.',
      'openai_polish_model': 'Model for polishing and rewriting (slower, stronger), e.g. gpt-5.5.',
      'lmstudio_url': 'Base URL of the local OpenAI-compatible server — LM Studio, llama-server, etc. — e.g. http://localhost:8585/v1.',
      'lmstudio_draft_model': 'Model for drafting and chat. Must match a model the server has loaded (see its /v1/models).',
      'lmstudio_polish_model': 'Model for polishing and rewriting. Can be the same as the draft model.',
      'lmstudio_context_tokens': 'Context size (tokens) the server was actually started with, e.g. llama-server\'s -c value. 0 = unknown, falls back to a size meant for cloud models — set this to avoid overflowing the server\'s real context on large requests (tree building, document summaries).',
      'ollama_url': 'Ollama server URL, e.g. http://127.0.0.1:11434. Always shown: the content scanner and Ollama embeddings use it even when text generation runs on another provider.',
      'ollama_draft_model': 'Ollama model for drafting and chat (must be pulled), e.g. llama3.1:latest.',
      'ollama_polish_model': 'Ollama model for polishing and rewriting, e.g. gemma4:12b.',
      'ollama_context_tokens': 'Context size (tokens) requested from Ollama; longer prompts are shortened to fit. Larger values use more GPU memory. 0 = let the Ollama server decide.',
      'ollama_thinking': 'Let thinking models reason before they answer. Off = answers start sooner, but hard questions can get weaker answers. No effect on models that cannot think.',
      'openrouter_draft_model': 'OpenRouter model id for drafting and chat, e.g. google/gemini-2.5-flash-preview.',
      'openrouter_polish_model': 'OpenRouter model id for polishing and rewriting, e.g. google/gemini-2.5-pro-preview.',
      'embedding_provider': 'Who computes the vectors: "local" = PaperMill itself on your GPU via sentence-transformers; "ollama" = your Ollama server; "openai" = the OpenAI API. Changing this requires re-ingesting all documents.',
      'embedding_model': 'The model used for creating vector embeddings.',
      'embedding_dim': 'Vector dimensionality of the embedding model (e.g., 1024 for Jina v3).',
      'last_embedding_model': 'The last embedding model used (changing this requires re-ingesting your documents).',
      'anthropic_api_key': 'API key from console.anthropic.com. Models are fixed in config (Sonnet for drafting, Opus for polishing).',
      'openai_api_key': 'API key for the endpoint above (OpenAI, or the compatible service set in Base URL).',
      'openrouter_api_key': 'API key from openrouter.ai.',
      'embedding_api_key': 'API key for the OpenAI embeddings endpoint.',
      'wiki_focus': 'Optional one-sentence statement of what this paper is about, e.g. "Argues that X causes Y using evidence from Z." Given to the Wiki compiler so it extracts concepts relevant to your paper instead of everything in each source. Leave empty for no steering.',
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
      'Wiki Compilation': 'book-open',
      'Document Export': 'file-text',
      'Server & Security': 'server',
      'Other': 'help-circle'
    },
    groups: [
      'General Settings',
      'Language Models (LLM)',
      'Embeddings',
      'Wiki Compilation',
      'Document Export',
      'Server & Security',
      'Other'
    ],
    // Display text for select options; the stored value stays the bare id.
    optionLabels: {
      embedding_provider: {
        local:  'local (GPU, sentence-transformers)',
        ollama: 'ollama (server at Ollama URL)',
        openai: 'openai (API)',
      },
    },
    optionLabel(key, p) { return (this.optionLabels[key] || {})[p] || p; },
    // The embedding model field means a different kind of name per provider.
    embeddingModelDesc: {
      local:  'Hugging Face model id, loaded with sentence-transformers on the local GPU, e.g. jinaai/jina-embeddings-v3.',
      ollama: 'Embedding model tag pulled into Ollama (see "ollama list"), e.g. nomic-embed-text or bge-m3. Chat models will not work here.',
      openai: 'OpenAI embedding model id, e.g. text-embedding-3-large.',
    },
    desc(k) {
      if (k === 'embedding_model') return this.embeddingModelDesc[this.settings.embedding_provider] || this.descriptions[k];
      return this.descriptions[k];
    },
    visible(k) {
      const llm = this.settings.llm_provider, emb = this.settings.embedding_provider;
      // openai_api_key is also the fallback key for OpenAI embeddings (core/embedder.py).
      if (k === 'openai_api_key') return llm === 'openai' || emb === 'openai';
      if (k === 'embedding_api_key') return emb === 'openai';
      if (SETTINGS_ALL_PROVIDER_FIELDS.includes(k)) return (SETTINGS_PROVIDER_FIELDS[llm] || []).includes(k);
      return true;
    },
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
      if (k === 'llm_provider' || k === 'ollama_url' || SETTINGS_ALL_PROVIDER_FIELDS.includes(k)) return 'Language Models (LLM)';
      if (k.startsWith('embedding_') || k === 'last_embedding_model') return 'Embeddings';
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
      'llm_provider', 'ollama_url', ...SETTINGS_ALL_PROVIDER_FIELDS,
      'embedding_provider', 'embedding_model', 'embedding_dim', 'last_embedding_model', 'embedding_api_key',
      'wiki_focus', 'wiki_auto_compile', 'wiki_compile_model_role', 'wiki_min_sources',
      'docx_font', 'docx_font_size', 'docx_line_spacing', 'docx_margin_inches',
      'api_host', 'api_port', 'api_token'
    ],
    groupKeys(g) {
      return Object.keys(this.settings).filter(k =>
        this.group(k)===g &&
        this.visible(k) &&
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
