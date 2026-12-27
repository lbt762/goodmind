# First public release

GoodMind includes a local research workbench, the LangGraph research pipeline, an offline Agent example, and a reproducible retrieval benchmark on synthetic material. The web workbench is intended for local use and the documented server command binds to `127.0.0.1`.

## Build the source candidate

Run this from a Git working copy after reviewing the working tree. The exporter packages current tracked and unignored source files within its release scope.

```powershell
python scripts/build_source_release.py dist/goodmind-source.zip
```

The exporter includes Python and frontend source, public defaults, tests and documentation. Project directories, run logs, `.env`, papers, the private RouteAudit evaluation materials, caches and build artifacts remain outside the archive. BGE-M3 weights are downloaded separately under the upstream model terms.

## Validate the archive

Extract into an empty directory. Follow the README to install and run the Agent example and public retrieval benchmark. Run the checks in [CONTRIBUTING.md](CONTRIBUTING.md), and build the frontend with `npm --prefix frontend ci` and `npm --prefix frontend run build`.

Check the extracted tree and any history you intend to publish for credentials and private material. The local source ZIP contains no Git metadata. Use a fresh repository initialized from the verified source candidate if you want the public repository to start with this reviewed snapshot.
