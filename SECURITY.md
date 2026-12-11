# Security policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Report them
privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository. Include steps to reproduce and the affected version.
You can expect an acknowledgement within a few days.

## Handling secrets

* API keys are read from environment variables or `.env`, which is
  git-ignored. Never commit real keys. `.env.example` contains placeholders
  only.
* Keys are held as `SecretStr` and are never logged or returned by the API.
  `finance-agent doctor` reports only whether each key is set.
* Set `APP_API_KEY` (or use an authenticating gateway) before exposing the
  service beyond localhost.

## Untrusted content

Web pages and uploaded documents are untrusted input that reaches the LLM.
The prompts instruct the model to treat evidence as data and to cite it.
Treat generated reports as research aids, not as verified facts.
