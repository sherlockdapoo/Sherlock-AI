# Sherlock AI secure training launcher

This FastAPI service lets the GitHub Pages dashboard dispatch the Sherlock CPU
cloud-training workflow without putting any GitHub token in browser JavaScript.

## Security model

- GitHub OAuth sign-in verifies identity only; only the sherlockdapoo account is accepted.
- OAuth requests ask for the minimal read:user scope. The OAuth token is discarded after identity verification.
- A separate fine-grained GitHub token is stored only in the Render environment. It is restricted to the single Sherlock-AI repository and Actions read/write permission.
- The browser receives only a random, single-use launch ticket that expires after two minutes.
- The ticket is sent to the static site in the URL fragment, which is not sent in HTTP requests or referrer headers.
- The dispatch endpoint requires the exact GitHub Pages Origin, validates inputs, checks for queued/running workflows, serializes concurrent dispatch attempts, and enforces a cooldown.
- No training job is started automatically by deployment or health checks.
- Short-lived OAuth launch tickets and the dispatch lock are process-local; keep this Render service at one instance. Horizontal scaling requires shared ticket/lock storage.

## Render deployment

Create a free Python web service from this repository with root directory launch-api,
build command pip install -r requirements.txt, start command
uvicorn main:app --host 0.0.0.0 --port $PORT, and health check /healthz.

Create a GitHub OAuth App with:
- Homepage URL: https://sherlockdapoo.github.io/Sherlock-AI/
- Authorization callback URL: the Render service URL plus /auth/callback

Create a fine-grained personal access token restricted to:
- Repository access: only Sherlock-AI
- Repository permissions: Actions Read and write
- Leave all other optional permissions disabled.

Set these Render environment variables:
- GITHUB_OAUTH_CLIENT_ID
- GITHUB_OAUTH_CLIENT_SECRET (secret)
- GITHUB_ACTIONS_TOKEN (fine-grained token; secret)
- OAUTH_CALLBACK_URL (the exact callback URL above)
- FRONTEND_ORIGIN=https://sherlockdapoo.github.io
- FRONTEND_URL=https://sherlockdapoo.github.io/Sherlock-AI/

Never put the OAuth client secret, fine-grained token, or access tokens in the
GitHub repository or the website JavaScript. Add secret values directly in
Render environment-variable settings, not in chat.
