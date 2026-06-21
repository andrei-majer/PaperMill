document.addEventListener('alpine:init', () => {
  Alpine.data('dashboardView', () => ({
    stats: {sources:0, sections:0, wikiPages:0},
    statusCounts: {},
    recentSources: [],
    _chart: null,
    // Teal-led palette so the chart matches the brand instead of Chart.js default blue.
    _palette: ['#0d8f83', '#ff765f', '#6366f1', '#0ea5e9', '#8fa09d', '#0b6f66'],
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
        this.recentSources = sources.slice(0, 5);
        const counts = {}; for (const s of sections) counts[s.status] = (counts[s.status]||0)+1;
        this.statusCounts = counts;
        this.$nextTick(() => this.mountChart());
      } catch(e) { this.$store.app.notify('error', 'Dashboard load failed: '+e.message); }
    },
    hasStatus() { return Object.keys(this.statusCounts).length > 0; },
    mountChart() {
      const el = this.$refs.statusChart; if (!el || !window.Chart) return;
      this.destroyChart();
      const labels = Object.keys(this.statusCounts);
      const cs = getComputedStyle(document.body);
      const ink = cs.getPropertyValue('--text-secondary').trim() || '#61706e';
      this._chart = new Chart(el, {
        type: 'doughnut',
        data: { labels, datasets: [{
          data: Object.values(this.statusCounts),
          backgroundColor: labels.map((_, i) => this._palette[i % this._palette.length]),
          borderWidth: 0,
          hoverOffset: 4,
        }] },
        options: {
          maintainAspectRatio: false,
          cutout: '64%',
          plugins: { legend: { position: 'bottom', labels: { color: ink, boxWidth: 10, boxHeight: 10, usePointStyle: true, font: { size: 12 } } } },
        },
      });
    },
    destroyChart() { if (this._chart) { this._chart.destroy(); this._chart = null; } },
  }));
});
