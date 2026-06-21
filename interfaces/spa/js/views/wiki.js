document.addEventListener('alpine:init', () => {
  if (window.cytoscape && window.cytoscapeFcose && !cytoscape.__fcoseRegistered) {
    cytoscape.use(window.cytoscapeFcose);
    cytoscape.__fcoseRegistered = true;
  }
  Alpine.data('wikiView', () => ({
    pages: {}, estimate: null, pageMarkdown: '', pageSources: [], progress: null,
    counts: {nodes:0, edges:0, docs:0}, _cy: null,
    searchQuery: '', show: {docs:true, concepts:true, entities:true}, hideOrphans: false,
    init() {
      this.$watch('$store.app.route', r => { if (r==='/wiki') this.load(); else this.destroyGraph(); });
      if (this.$store.app.route==='/wiki') this.load();
    },
    async load() {
      try {
        this.pages = await API.req('GET','/api/wiki/pages');
        const g = await API.req('GET','/api/wiki/graph');
        this.counts = {nodes: g.nodes.length, edges: g.edges.length,
                       docs: g.nodes.filter(n => n.kind==='docs').length};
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
    async openPage(kind, slug) {
      try {
        const r = await API.req('GET',`/api/wiki/pages/${kind}/${encodeURIComponent(slug)}`);
        const md = r.markdown || '';
        this.pageSources = this._extractSources(md);
        // Drop the raw "## Sources" provenance block from the rendered body —
        // it's shown as clean chips below instead of raw [[doc:…]] syntax.
        this.pageMarkdown = md.replace(/\n#{1,6}\s*Sources[\s\S]*$/i, '').trimEnd();
        this.$nextTick(() => { if (window.lucide) lucide.createIcons(); });
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    // Parse `- [[doc:NAME]] pp. a-b` provenance lines from a wiki page's
    // markdown into dedup'd {file, pages} chips ("Derived from sources").
    _extractSources(md) {
      const re = /\[\[doc:([^\]]+)\]\](?:\s*pp\.\s*(\d+)-(\d+))?/g;
      const seen = new Set(), out = [];
      let m;
      while ((m = re.exec(md)) !== null) {
        const file = m[1].trim();
        let pages = '';
        if (m[2]) pages = (!m[3] || m[2] === m[3]) ? ('p.' + m[2]) : ('p.' + m[2] + '–' + m[3]);
        const key = file + '|' + pages;
        if (seen.has(key)) continue;
        seen.add(key); out.push({file, pages});
      }
      return out;
    },
    _nodeSize(deg) { return Math.max(16, Math.min(64, 16 + (deg||0)*6)); },
    _layoutOpts() {
      return window.cytoscapeFcose
        ? {name:'fcose', animate:false, quality:'default', nodeRepulsion:6000, idealEdgeLength:80, gravity:0.25}
        : {name:'cose', animate:false};
    },
    mountGraph(g) {
      const el = this.$refs.graph; if (!el || !window.cytoscape) return;
      this.destroyGraph();
      this._cy = cytoscape({
        container: el,
        elements: [
          ...g.nodes.map(n => ({data:{id:n.id, label:n.label, kind:n.kind, deg:n.degree||0, size:this._nodeSize(n.degree)}})),
          ...g.edges.map(e => ({data:{source:e.source, target:e.target, etype:e.etype}})),
        ],
        style: [
          {selector:'node', style:{
            'label':'data(label)', 'width':'data(size)', 'height':'data(size)',
            'font-size':9, 'min-zoomed-font-size':7, 'text-valign':'bottom', 'text-margin-y':2,
            'color':'#475569', 'border-width':1, 'border-color':'#ffffff'}},
          {selector:'node[kind = "docs"]',     style:{'background-color':'#6366f1', 'shape':'round-rectangle'}},
          {selector:'node[kind = "concepts"]', style:{'background-color':'#0ea5e9', 'shape':'ellipse'}},
          {selector:'node[kind = "entities"]', style:{'background-color':'#10b981', 'shape':'ellipse'}},
          {selector:'edge', style:{'curve-style':'bezier', 'width':1.5,
            'line-color':'#94a3b8', 'target-arrow-color':'#94a3b8', 'target-arrow-shape':'triangle', 'arrow-scale':0.7}},
          {selector:'edge[etype = "contrib"]', style:{'line-style':'dashed', 'width':1,
            'line-color':'#cbd5e1', 'target-arrow-shape':'none'}},
          {selector:'.faded', style:{'opacity':0.12, 'text-opacity':0.12}},
          {selector:'node:selected', style:{'border-width':3, 'border-color':'#f59e0b'}},
        ],
        layout: {name:'preset'},
      });
      this._cy.on('mouseover','node', e => {
        const keep = e.target.closedNeighborhood();
        this._cy.elements().addClass('faded'); keep.removeClass('faded');
      });
      this._cy.on('mouseout','node', () => this._cy.elements().removeClass('faded'));
      this._cy.on('tap','node', evt => {
        const d = evt.target.data();
        this.openPage(d.kind, d.id);
        this._cy.animate({fit:{eles: evt.target.closedNeighborhood(), padding:60}}, {duration:300});
      });
      this.applyFilters();
      this._runLayout();
    },
    search() {
      const q = (this.searchQuery||'').trim().toLowerCase();
      if (!q || !this._cy) return;
      const hit = this._cy.nodes().filter(n => (n.data('label')||'').toLowerCase().includes(q));
      if (!hit.length) { this.$store.app.notify('error', 'No matching node'); return; }
      this._cy.elements().unselect();
      hit[0].select();
      this._cy.animate({fit:{eles: hit[0].closedNeighborhood(), padding:80}}, {duration:300});
    },
    applyFilters() {
      if (!this._cy) return;
      this._cy.batch(() => {
        this._cy.nodes().forEach(n => n.style('display', this.show[n.data('kind')] ? 'element' : 'none'));
        if (this.hideOrphans) {
          this._cy.nodes().forEach(n => {
            if (n.style('display') === 'none') return;
            const linked = n.connectedEdges().some(e => {
              const o = e.source().id() === n.id() ? e.target() : e.source();
              return o.style('display') !== 'none';
            });
            if (!linked) n.style('display', 'none');
          });
        }
      });
    },
    _runLayout() {
      if (!this._cy) return;
      const l = this._cy.layout(this._layoutOpts());
      l.one('layoutstop', () => { this._cy.resize(); this._cy.fit(undefined, 40); });
      l.run();
    },
    fit() { if (this._cy) this._cy.fit(undefined, 40); },
    relayout() { this._runLayout(); },
    destroyGraph() { if (this._cy) { this._cy.destroy(); this._cy = null; } },
  }));
});
