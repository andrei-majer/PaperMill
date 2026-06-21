document.addEventListener('alpine:init', () => {
  Alpine.store('app', {
    token: localStorage.getItem('papermill_token') || '',
    ready: false,
    route: location.hash.slice(1) || '/',
    nav: [
      {route:'/',        label:'Dashboard',    icon:'layout-dashboard'},
      {route:'/sources', label:'Sources',      icon:'files'},
      {route:'/write',   label:'Writing',      icon:'pen-line'},
      {route:'/chat',    label:'Chat',         icon:'message-square'},
      {route:'/wiki',    label:'Wiki',         icon:'network'},
      {route:'/biblio',  label:'Bibliography', icon:'book-marked'},
      {route:'/scanner', label:'Scanner',      icon:'shield-check'},
      {route:'/export',  label:'Export',       icon:'download'},
      {route:'/settings',label:'Settings',     icon:'settings'},
    ],
    notifications: [],
    _nid: 0,
    notify(level, message) {
      const id = ++this._nid;
      this.notifications.push({id, level, message});
      setTimeout(() => this.dismiss(id), 6000);
    },
    dismiss(id) { this.notifications = this.notifications.filter(n => n.id !== id); },
    setToken(t) { this.token = t; if (t) localStorage.setItem('papermill_token', t); else localStorage.removeItem('papermill_token'); },
    theme: localStorage.getItem('papermill_theme') || 'light',
    toggleTheme() {
      this.theme = this.theme === 'dark' ? 'light' : 'dark';
      localStorage.setItem('papermill_theme', this.theme);
      document.body.classList.toggle('dark-mode', this.theme === 'dark');
    },
  });

  const apply = () => { document.body.classList.toggle('dark-mode', (Alpine.store('app').theme === 'dark')); Alpine.store('app').route = location.hash.slice(1) || '/'; if (window.lucide) lucide.createIcons(); };
  window.addEventListener('hashchange', apply);
  apply();
});

window.renderMd = function(text) {
  if (!text) return '';
  let html = window.marked ? marked.parse(text, {breaks:true}) : text;
  // Sanitize: content can derive from ingested PDFs (chat answers, wiki pages),
  // an untrusted source — strip <script>, on* handlers, etc. before x-html injection.
  if (window.DOMPurify) html = DOMPurify.sanitize(html, {USE_PROFILES: {html: true}});
  return html.replace(/\[Ref (\d+)\]/g, '<a href="#ref-$1" class="cite">[Ref $1]</a>');
};
