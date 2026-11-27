// MathRex AI - secure config endpoint (Vercel serverless, Node 18+).
// The persistent GEMINI_API_KEY lives ONLY on the server.
// The browser receives a short-lived ephemeral token (never the key), and
// token minting is gated by an owner-set access code (ACCESS_CODE env var),
// so random visitors cannot consume the owner's Gemini quota.
module.exports = async (req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET,OPTIONS');
  res.setHeader('Cache-Control', 'no-store, max-age=0');

  if (req.method === 'OPTIONS') {
    return res.status(200).end();
  }

  const apiKey = process.env.GEMINI_API_KEY || '';
  const model = process.env.GEMINI_MODEL || 'models/gemini-3.8-live';
  const accessCode = process.env.ACCESS_CODE || '';

  // Local/dev mode without a server key: the browser falls back to asking
  // the user for a key, stored only in that browser's localStorage.
  if (!apiKey) {
    return res.status(200).json({ token: '', model, devMode: true });
  }

  // Fail closed: without an owner-configured access code, no tokens are minted.
  if (!accessCode) {
    return res.status(403).json({ error: 'access-not-configured' });
  }

  const url = new URL(req.url, 'http://localhost');
  const provided = url.searchParams.get('code') || '';
  if (provided !== accessCode) {
    return res.status(401).json({ error: 'invalid-access-code' });
  }

  try {
    const now = Date.now();
    const tokenRes = await fetch('https://generativelanguage.googleapis.com/v1beta/auth_tokens', {
      method: 'POST',
      headers: {
        'x-goog-api-key': apiKey,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        uses: 1, // token starts a single Live session
        expireTime: new Date(now + 30 * 60 * 1000).toISOString(),
        newSessionExpireTime: new Date(now + 2 * 60 * 1000).toISOString(),
        liveConnectConstraints: {
          model,
          config: {
            sessionResumption: {},
            responseModalities: ['AUDIO']
          }
        }
      })
    });

    if (!tokenRes.ok) {
      const detail = (await tokenRes.text()).slice(0, 300).replaceAll(apiKey, '[redacted]');
      return res.status(502).json({ error: 'token-creation-failed', status: tokenRes.status, detail });
    }

    const data = await tokenRes.json();
    return res.status(200).json({ token: data.name || '', model });
  } catch (err) {
    return res.status(502).json({ error: 'token-creation-failed' });
  }
};
