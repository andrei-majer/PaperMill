document.addEventListener('alpine:init', () => {
  Alpine.data('wikiView', () => ({
    pages: {}, estimate: null, pageMarkdown: '', progress: null, counts: {nodes:0, edges:0}, _cy: null,
    init() { this.$watch('$store.app.route', r => { if (r==='/wiki') this.load(); else this.destroyGraph(); }); if (this.$store.app.route==='/wiki') this.load(); },
    async load() {
      try {
        this.pages = await API.req('GET','/api/wiki/pages');
        const g = await API.req('GET','/api/wiki/graph');
        this.counts = {nodes: g.nodes.length, edges: g.edges.length};
        this.$nextTick(() => this.mountGraph(g));
        this.getEstimate();
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async getEstimate() { try { const r = await API.req('GET','/api/wiki/estimate'); this.estimate = r.estimate; } catch(e){ this.$store.app.notify('error', e.message); } },
    async compile() {
      try {
        const {job_id} = await API.req('POST','/api/wiki/compile', {scope:'full'});
        this.progress = {current:0,total:0,message:'starting'};
        API.streamJob(job_id, {
          onProgress: p => this.progress = p,
          onDone: () => { this.progress=null; this.$store.app.notify('success','Wiki compiled'); this.load(); },
          onError: m => { this.progress=null; this.$store.app.notify('error', m); },
        });
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async openPage(kind, slug) { try { const r = await API.req('GET',`/api/wiki/pages/${kind}/${slug}`); this.pageMarkdown = r.markdown; } catch(e){ this.$store.app.notify('error', e.message); } },
    mountGraph(g) {
      const el = this.$refs.graph; if (!el || !window.cytoscape) return;
      this.destroyGraph();
      this._cy = cytoscape({
        container: el,
        elements: [
          ...g.nodes.map(n => ({data:{id:n.id, label:n.label, kind:n.kind}})),
          ...g.edges.map(e => ({data:{source:e.source, target:e.target}})),
        ],
        style: [{selector:'node', style:{'label':'data(label)'}}, {selector:'edge', style:{'curve-style':'bezier','target-arrow-shape':'triangle'}}],
        layout: {name:'cose'},
      });
      this._cy.on('tap','node', evt => { const d = evt.target.data(); this.openPage(d.kind, d.id); });
    },
    destroyGraph() { if (this._cy) { this._cy.destroy(); this._cy = null; } },
  }));
});
