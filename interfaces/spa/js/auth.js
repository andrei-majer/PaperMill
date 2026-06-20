document.addEventListener('alpine:init', () => {
  Alpine.data('authGate', () => ({
    value: '', error: '', busy: false,
    async submit() {
      this.error=''; this.busy=true;
      try {
        const r = await fetch('/api/auth/check', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({token: this.value})});
        const d = await r.json();
        if (d.ok) { Alpine.store('app').setToken(this.value); }
        else { this.error = 'Invalid token.'; }
      } catch(e) { this.error = 'Could not reach the server.'; }
      finally { this.busy=false; }
    },
  }));
});
