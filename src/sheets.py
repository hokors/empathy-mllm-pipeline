"""Optional Google Sheets output. Mirrors results/*.jsonl into a sheet. Disabled (with a message) if not configured.
Setup: create a Google Cloud service account, download its JSON key, share the target sheet with the account's
email (Editor), then set GSHEET_ID and GOOGLE_SERVICE_ACCOUNT_JSON in .env."""
import json
import os
import time

COLUMNS = ["video_id", "platform", "source_video", "segment", "type", "seg_idx", "start", "end", "model", "model_id", "mode", "label", "is_dyad", "petal_id",
           "petal", "level", "main_modality", "modality_valid", "valid", "explanation", "latency_s", "input_tokens", "output_tokens", "error", "raw_output"]


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    s = v if isinstance(v, (int, float)) else str(v)
    return s[:5000] if isinstance(s, str) else s  # Sheets cell limit is 50k chars; stay well below


class SheetsSink:
    def __init__(self, cfg, worksheet=None, client=None):
        self.enabled = False
        self.buffer = []
        self.flush_every = cfg["sheets"]["flush_every"]
        self.tab = cfg["sheets"]["results_tab"]
        sheet_id = os.environ.get("GSHEET_ID")
        creds = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
        if not cfg["sheets"]["enabled"]:
            return
        if worksheet is None and not (sheet_id and creds and os.path.exists(creds)):
            print("[sheets] not configured (GSHEET_ID / GOOGLE_SERVICE_ACCOUNT_JSON) -> writing local files only")
            return
        if worksheet is None:
            import gspread
            gc = client or gspread.service_account(filename=creds)
            sh = gc.open_by_key(sheet_id)
            try:
                worksheet = sh.worksheet(self.tab)
            except gspread.WorksheetNotFound:
                worksheet = sh.add_worksheet(self.tab, rows=1000, cols=len(COLUMNS))
        self.ws = worksheet
        if not self.ws.get_all_values():
            self.ws.append_row(COLUMNS)
        self.enabled = True
        print(f"[sheets] writing to tab '{self.tab}'")

    def add(self, rec):
        if not self.enabled:
            return
        self.buffer.append([_cell(rec.get(c)) for c in COLUMNS])
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self):
        if not self.enabled or not self.buffer:
            return
        for attempt in range(5):
            try:
                self.ws.append_rows(self.buffer, value_input_option="RAW")
                self.buffer = []
                return
            except Exception as e:  # quota / transient
                print(f"[sheets] append failed ({e}); retrying")
                time.sleep(2 ** attempt)
        print("[sheets] giving up on this batch; results are still safe in results/*.jsonl")

    def rewrite_all(self, records):
        """Idempotent full resync from the local jsonl files."""
        if not self.enabled:
            return
        self.ws.clear()
        rows = [COLUMNS] + [[_cell(r.get(c)) for c in COLUMNS] for r in records]
        self.ws.update(rows, "A1", value_input_option="RAW")


def push_transcripts(cfg, df):
    """Write the Whisper transcripts to their own tab (full overwrite)."""
    sheet_id, creds = os.environ.get("GSHEET_ID"), os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    if not (cfg["sheets"]["enabled"] and sheet_id and creds and os.path.exists(creds)):
        return
    import gspread
    sh = gspread.service_account(filename=creds).open_by_key(sheet_id)
    tab = cfg["sheets"]["transcripts_tab"]
    try:
        ws = sh.worksheet(tab)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(tab, rows=1000, cols=len(df.columns))
    ws.clear()
    ws.update([list(df.columns)] + df.fillna("").astype(str).values.tolist(), "A1", value_input_option="RAW")
    print(f"[sheets] transcripts -> tab '{tab}'")


def main():
    """python -m src.sheets : resync everything in results/ to the sheet."""
    from .common import load_config, p
    cfg = load_config()
    sink = SheetsSink(cfg)
    recs = []
    for f in sorted(p(cfg["paths"]["results_dir"]).glob("*.jsonl")):
        recs += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    sink.rewrite_all(recs)
    print(f"[sheets] resynced {len(recs)} rows")


if __name__ == "__main__":
    main()
