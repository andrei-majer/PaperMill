document.addEventListener('alpine:init', () => {
  Alpine.data('biblioView', () => ({
    refs: [], doi: '', busy: false,
    init() { this.$watch('$store.app.route', r => { if (r==='/biblio') this.load(); }); if (this.$store.app.route==='/biblio') this.load(); },
    async load() { try { this.refs = await API.req('GET','/api/refs'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async add() {
      const doi = this.doi.trim(); if (!doi) return;
      this.busy=true;
      try { await API.req('POST','/api/refs', {doi}); this.doi=''; this.$store.app.notify('success','Added'); this.load(); }
      catch(e){ this.$store.app.notify('error', e.message); }
      finally { this.busy=false; }
    },
    async del(key) { try { await API.req('DELETE','/api/refs?key='+encodeURIComponent(key)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
