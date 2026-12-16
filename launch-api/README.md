# Sherlock AI secure training launcher

This small FastAPI service allows the GitHub Pages dashboard to dispatch the
Sherlock CPU cloud-training workflow without putting a GitHub token in browser
JavaScript.

## Security model

- GitHub OAuth sign-in is required; only the `sherlockdapoo` account is accepted.
- OAuth requests ask for `read:user workflow` scopes.
- The OAuth access token stays in server memory and is never returned to the browser.
- The callback creates a random, single-use launch ticket that expires after two minutes.
- The ticket is sent to the static site in the URL fragment, which is not sent in HTTP requests or referrer headers.
- The dispatch endpoint requires the exact GitHub Pages Origin, validates inputs, checks for queued/running workflows, and enforces a cooldown.
- No training job is started automatically by deployment or health checks.

## Render deployment

Create a free Python web service from this repository with root directory
`launch-api`, build command `pip install -r requirements.txt`, start command
`uvicorn main:app --host 0.0.0.0 --port $PORT`, and health check `/healthz`.

Create a GitHub OAuth App with:
- Homepage URL: `https://sherlockdapoo.github.io/Sherlock-AI/`
- Authorization callback URL: the Render service URL plus `/auth/callback`

Set these Render environment variables:
- `GITHUB_OAUTH_CLIENT_ID`
- `GITHUB_OAUTH_CLIENT_SECRET` (secret)
- `OAUTH_CALLBACK_URL` (the exact callback URL above)
- `FRONTEND_ORIGIN=https://sherlockdapoo.github.io`
- `FRONTEND_URL=https://sherlockdapoo.github.io/Sherlock-AI/`

Do not put the OAuth client secret or access tokens in the GitHub repository or
the website's JavaScript.
