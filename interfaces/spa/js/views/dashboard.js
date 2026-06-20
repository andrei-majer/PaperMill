document.addEventListener('alpine:init', () => {
  Alpine.data('dashboardView', () => ({
    stats: {sources:0, sections:0, wikiPages:0},
    statusCounts: {},
    _chart: null,
    init() {
      this.$watch('$store.app.route', (r) => { if (r === '/') this.load(); else this.destroyChart(); });
      if (this.$store.app.route === '/') this.load();
    },
    async load() {
      try {
        const [sources, sections, pages] = await Promise.all([
          API.req('GET','/api/sources'), API.req('GET','/api/sections'), API.req('GET','/api/wiki/pages'),
        ]);
        this.stats = {sources: sources.length, sections: sections.length, wikiPages: Object.keys(pages).length};
        const counts = {}; for (const s of sections) counts[s.status] = (counts[s.status]||0)+1;
        this.statusCounts = counts;
        this.$nextTick(() => this.mountChart());
      } catch(e) { this.$store.app.notify('error', 'Dashboard load failed: '+e.message); }
    },
    mountChart() {
      const el = this.$refs.statusChart; if (!el || !window.Chart) return;
      this.destroyChart();
      this._chart = new Chart(el, {type:'doughnut', data:{labels:Object.keys(this.statusCounts), datasets:[{data:Object.values(this.statusCounts)}]}, options:{plugins:{legend:{position:'bottom'}}}});
    },
    destroyChart() { if (this._chart) { this._chart.destroy(); this._chart = null; } },
  }));
});
