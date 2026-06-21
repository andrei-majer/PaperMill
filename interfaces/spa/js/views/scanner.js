document.addEventListener('alpine:init', () => {
  Alpine.data('scannerView', () => ({
    rules: [], allowlist: [], quarantine: [], allow: {file_hash:'', filename:'', reason:''},
    init() { this.$watch('$store.app.route', r => { if (r==='/scanner') this.load(); }); if (this.$store.app.route==='/scanner') this.load(); },
    async load() {
      try {
        [this.rules, this.allowlist, this.quarantine] = await Promise.all([
          API.req('GET','/api/scanner/rules'), API.req('GET','/api/scanner/allowlist'), API.req('GET','/api/scanner/quarantine'),
        ]);
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async addAllow() {
      if (!this.allow.file_hash) return;
      try { await API.req('POST','/api/scanner/allowlist', this.allow); this.allow={file_hash:'',filename:'',reason:''}; this.load(); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async removeAllow(hash) { try { await API.req('DELETE','/api/scanner/allowlist?file_hash='+encodeURIComponent(hash)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    async release(filename) { try { await API.req('POST','/api/scanner/quarantine/release', {filename}); this.$store.app.notify('success','Released & allowlisted: '+filename); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
