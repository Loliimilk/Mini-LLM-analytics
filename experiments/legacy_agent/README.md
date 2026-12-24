# Legacy pandas agent

This is the original Russian-language experiment. It supports CSV and Excel uploads,
multiple tables, chat history, an optional analysis context, charts and retries.
It is kept here for comparison while the main package is rebuilt.

**The model can execute Python with the permissions of the application process.**
The regular expression filter, system prompt and acknowledgement checkbox do not
isolate that code. File contents, tool results and chat history may reach the model
provider or appear in logs. Charts use shared files in the working directory.

Keep this experiment off public servers. Use only synthetic inputs in a disposable,
isolated environment without access to personal files, production credentials or
shared storage. A Python virtual environment alone does not provide that isolation.

## Reproducing the original experiment

Inside that isolated environment, work from this directory. The old dependencies
are preserved in `requirements.txt` and are outside the main lockfile and CI checks.
Compatibility with current provider and library releases is unverified.

1. Install the experimental dependencies with `python -m pip install -r requirements.txt`.
2. Set `API_KEY`, `MODEL` and `API_URL` using the local `.env.example` as a template.
   Use a disposable key with a low spending limit. Generated code may read it.
3. Run `python -m streamlit run app.py --server.address=127.0.0.1`.

The [main demo](../../README.md) runs independently of this directory.
