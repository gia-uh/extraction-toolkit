# Security

This is a local-first toolkit. Model downloads are explicit (`xtk models
download`) and go to the toolkit cache, never to the HuggingFace cache. The REST
server is optional and intended for local or trusted deployments; put it behind
an authenticated reverse proxy before exposing it.

Please report security issues privately to the maintainers at GIA-UH rather than
opening a public issue.
