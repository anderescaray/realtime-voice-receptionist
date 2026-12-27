// Shared by the test page and the React bundle. Only the public key reaches the browser.
let loading;
function loadWidget() {
  if (window.turnstile) return Promise.resolve();
  return loading ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    script.onload = resolve;
    script.onerror = reject;
    document.head.append(script);
  });
}

export function mountChallenge(element, language, onToken, onFailure) {
  let disposed = false;
  let widget;
  async function mount() {
    const response = await fetch("/api/call-config");
    if (!response.ok) throw new Error("Missing call configuration");
    const config = await response.json();
    if (disposed) return;
    if (config.disabled === true) return onToken("");
    if (!config.siteKey) throw new Error("Missing site key");
    await loadWidget();
    if (disposed) return;
    widget = window.turnstile.render(element, {
      sitekey: config.siteKey,
      language,
      callback: (token) => { if (!disposed) onToken(token); },
      "expired-callback": () => { if (!disposed) onToken(null); },
      "error-callback": () => { if (!disposed) onFailure(); },
    });
  }
  mount().catch(() => { if (!disposed) onFailure(); });
  return () => {
    disposed = true;
    if (widget !== undefined) window.turnstile.remove(widget);
  };
}
