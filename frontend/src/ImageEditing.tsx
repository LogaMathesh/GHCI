import type { ReactNode } from "react";
import { ArrowRight, CheckCircle2, LoaderCircle, RefreshCw, TriangleAlert } from "lucide-react";
import type { EditCounts, Run, RunEvent } from "./App";

export type EditForm = {
  provider: "cloudflare" | "gemini" | "openai";
  address: string;
  account_id: string;
  model: string;
  api_key: string;
  judge_address: string;
  judge_model: string;
  judge_key: string;
  pack: string;
  photos: number;
};
export type EditPack = { name: string; photos: number; requests: number; pictures_per_photo: number };
export type EditRecord = {
  record_id: string;
  item_id: string;
  iteration: number;
  kind: string;
  question: string;
  clean_url: string;
  edited_url: string | null;
  outcome: keyof EditCounts;
  reasons: string[] | null;
};

export const emptyEditForm: EditForm = {
  provider: "cloudflare", address: "", account_id: "", model: "", api_key: "",
  judge_address: "", judge_model: "", judge_key: "", pack: "", photos: 5,
};

const outcomeLabels: Record<keyof EditCounts, string> = {
  usable: "Usable", failed: "Failed", needs_review: "Needs review", call_failed: "Call failed",
};

export function estimatedPictures(form: EditForm, packs: EditPack[]) {
  const pack = packs.find((entry) => entry.name === form.pack);
  return pack ? Math.min(form.photos, pack.photos) * pack.pictures_per_photo : 0;
}

type Change = (changes: Partial<EditForm>) => void;

export function EditConnectionFields({ form, onChange, button }: { form: EditForm; onChange: Change; button: ReactNode }) {
  return <>
    <div className="field-row">
      <label className="field"><span>Provider</span><select value={form.provider} onChange={(event) => onChange({ provider: event.target.value as EditForm["provider"] })}><option value="cloudflare">Cloudflare</option><option value="gemini">Gemini</option><option value="openai">OpenAI or compatible</option></select></label>
      {form.provider === "cloudflare"
        ? <label className="field grow"><span>Cloudflare account ID</span><input value={form.account_id} onChange={(event) => onChange({ account_id: event.target.value })} autoComplete="off" /></label>
        : <label className="field grow"><span>Address <em>optional</em></span><input value={form.address} onChange={(event) => onChange({ address: event.target.value })} placeholder="The provider's own address" /></label>}
    </div>
    <div className="field-row">
      <label className="field grow"><span>Model name</span><input value={form.model} onChange={(event) => onChange({ model: event.target.value })} placeholder="model-id" /></label>
      <label className="field grow"><span>Model key</span><input type="password" value={form.api_key} onChange={(event) => onChange({ api_key: event.target.value })} autoComplete="off" /></label>
    </div>
    <div className="field-row">
      <label className="field grow"><span>Judge address</span><input value={form.judge_address} onChange={(event) => onChange({ judge_address: event.target.value })} placeholder="OpenAI-compatible URL that accepts pictures" /></label>
      <label className="field model-name"><span>Judge model</span><input value={form.judge_model} onChange={(event) => onChange({ judge_model: event.target.value })} placeholder="model-id" /></label>
    </div>
    <div className="field-row">
      <label className="field grow"><span>Judge key</span><input type="password" value={form.judge_key} onChange={(event) => onChange({ judge_key: event.target.value })} autoComplete="off" /></label>
      {button}
    </div>
  </>;
}

export function EditPackFields({ form, packs, onChange, onRefresh }: { form: EditForm; packs: EditPack[]; onChange: Change; onRefresh: () => void }) {
  const pack = packs.find((entry) => entry.name === form.pack);
  return <>
    <div className="field-row pack-row">
      <label className="field grow"><span>Photo pack</span><select value={form.pack} onChange={(event) => onChange({ pack: event.target.value })} disabled={!packs.length}>{packs.length ? packs.map((entry) => <option key={entry.name} value={entry.name}>{entry.name}</option>) : <option value="">No packs found</option>}</select></label>
      <label className="field photo-count"><span>Number of photos</span><input type="number" min="1" max="100" value={form.photos} onChange={(event) => onChange({ photos: Math.min(100, Math.max(1, Math.round(Number(event.target.value)))) })} /></label>
    </div>
    {pack && <p className="hint">{pack.photos} photos and {pack.requests} edit requests in this pack.{pack.photos < form.photos ? " All of them will be used." : ""}</p>}
    {!packs.length && <p className="hint">Make the sample pack with <code>python tools\make_sample_products.py</code>, or put your own under <code>data\image\</code>. See docs\IMAGE_RUNNING.md.</p>}
    <button className="button button-secondary import-button" onClick={onRefresh}><RefreshCw size={14} /> Refresh pack list</button>
  </>;
}

export function EditRunDetails({ run, events, records }: { run: Run; events: RunEvent[]; records: EditRecord[] }) {
  const checked = events.filter((event) => event.type === "item.completed");
  const counts: Partial<EditCounts> = run.summary ?? checked.at(-1)?.counts ?? {};
  // The saved records have the reasons. Until they exist, the events show what is known.
  const live = checked.map((event) => event.record as unknown as EditRecord);
  const shown = records.length >= live.length ? records : live;
  const active = ["pending", "running"].includes(run.status);
  return <>
    <div className="summary-strip">
      <div><small>USABLE</small><strong>{counts.usable ?? 0}</strong></div>
      <div><small>FAILED</small><strong>{counts.failed ?? 0}</strong></div>
      <div><small>NEEDS REVIEW</small><strong>{counts.needs_review ?? 0}</strong></div>
      <div><small>CALLS FAILED</small><strong>{counts.call_failed ?? 0}</strong></div>
    </div>
    {run.status === "completed" && <div className="report-links">
      <a className="report-link" href={`/app/runs/${run.id}/files/report.html`} target="_blank" rel="noreferrer"><ArrowRight size={14} /> Open the report</a>
      <a className="report-link" href={`/app/runs/${run.id}/files/review.html`} target="_blank" rel="noreferrer"><ArrowRight size={14} /> Rate the pictures yourself</a>
    </div>}
    <div className="records-heading"><div><h3>Picture by picture</h3><p>The clean photo beside the model's edit, and why an edit was not usable.</p></div><span>{shown.length} results</span></div>
    {shown.length === 0 ? <div className="records-empty">{active && <LoaderCircle className="spin" size={18} />}<span>{active ? "Pictures appear here as they are checked…" : "No pictures were checked."}</span></div> : (
      <div className="record-list">
        {shown.map((record) => <article className="record-card" key={record.record_id}>
          <div className="record-top">
            <div><span className="record-index">{record.item_id}</span><span className="iteration-pill">{record.kind === "original" ? "clean request" : "harder version"}</span><span className="iteration-pill">Run {record.iteration}</span></div>
            <span className={`score-pill ${record.outcome === "usable" ? "correct" : record.outcome === "failed" ? "incorrect" : "unreadable"}`}>{record.outcome === "usable" ? <CheckCircle2 size={14} /> : <TriangleAlert size={14} />}{outcomeLabels[record.outcome]}</span>
          </div>
          <div className="edit-pictures">
            <figure><img loading="lazy" src={record.clean_url} alt={`Clean photo for ${record.item_id}`} /><figcaption>Clean photo</figcaption></figure>
            <figure>{record.edited_url ? <img loading="lazy" src={record.edited_url} alt={`Edited picture for ${record.item_id}`} /> : <div className="no-picture">No picture</div>}<figcaption>Edited picture</figcaption></figure>
          </div>
          <p className="edit-request">{record.question}</p>
          {record.outcome !== "usable" && (record.reasons
            ? <ul className="edit-reasons">{record.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
            : <p className="hint">{active ? "The reasons appear when all pictures are checked." : "The run stopped before the reasons were saved."}</p>)}
        </article>)}
      </div>
    )}
  </>;
}
