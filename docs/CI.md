# CI / CD (GitHub Actions)

Workflow: `.github/workflows/ci.yml`. Triggers: push (any branch), `v*` tags, pull requests, manual dispatch. Permissions: `contents: read` only.

## Jobs

| Job | What it does |
|---|---|
| `test` | `uv sync --frozen` (dev group included), `uv run dvc pull` from the committed local remote `dvc-store/` (fails the job if the packaged remote cannot be read), `uv run pytest -q --junitxml=reports/junit.xml`, uploads `junit` artifact. |
| `secret-scan` | `git grep` over tracked files for Slack webhook URLs, Docker Hub/GitHub PATs and long `Bearer` tokens. Fails the run on a match. |
| `build` | Needs `test`. Buildx builds the root `Dockerfile` with GHA layer cache. Adds OCI labels (`revision` = commit SHA, `version` = `VERSION`). |

### Image tags (`docker/metadata-action`)
- `sha-<short>` on every build
- branch name (e.g. `main`), `pr-<n>` for PRs
- `X.Y.Z` and `X.Y` from `vX.Y.Z` git tags
- on `main`: `latest` and `<VERSION>-<shortsha>` (e.g. `0.1.0-a1b2c3d`)

### When it pushes
Only on a **push to `main` or a `v*` tag**. PRs and feature branches build without pushing.

## Registry credentials
No repository secrets are required: the build job logs in to GHCR with the workflow's ephemeral `GITHUB_TOKEN` (`packages: write`).

Image: `ghcr.io/m-ayan-asif/nvda-22i-1097` (tags `sha-<short>`, `main`, `latest`, `<VERSION>-<short>`, semver on `v*` tags). The package is private by default (like the repo); grant the instructors read access under the package settings if needed.

## Verifying a publish
1. Push to `main` (or `git tag v0.1.0 && git push origin v0.1.0`).
2. Actions tab -> `ci` run -> `build` job: "Log in to GHCR" ran, and the job summary lists `Pushed: true` plus the tags.
3. `docker pull ghcr.io/m-ayan-asif/nvda-22i-1097:latest` (after `gh auth token | docker login ghcr.io -u m-ayan-asif --password-stdin`), then
   `docker inspect --format '{{json .Config.Labels}}' ghcr.io/m-ayan-asif/nvda-22i-1097:latest` and check that `org.opencontainers.image.revision` matches the commit SHA.
4. Lint locally: `docker run --rm -v "$PWD:/repo" -w /repo rhysd/actionlint:latest`
