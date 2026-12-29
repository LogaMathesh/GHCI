import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  Check,
  CheckCircle2,
  Circle,
  Clock3,
  FileImage,
  FileText,
  Image as ImageIcon,
  LoaderCircle,
  Play,
  Radio,
  RefreshCw,
  Settings2,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
  Upload,
  X,
} from "lucide-react";
import { EditConnectionFields, EditPackFields, EditRunDetails, emptyEditForm, estimatedPictures, type EditForm, type EditPack, type EditRecord } from "./ImageEditing";

type Modality = "text" | "image" | "image_edit";
type Dataset = {
  id: string;
  name: string;
  modality: Modality;
  item_count: number;
  numeric_answers?: boolean;
  items?: DatasetItem[];
};
type DatasetItem = {
  item_id: string;
  question: string;
  answer: string;
  image_asset_id?: string;
};
export type EditCounts = { usable: number; failed: number; needs_review: number; call_failed: number };
export type Run = {
  id: string;
  dataset_id: string;
  status: "pending" | "running" | "completed" | "failed";
  modality: Modality;
  model: string;
  endpoint: string;
  runs_per_item: number;
  temperature: number;
  image_transform: string;
  answer_mode: "numeric" | "exact";
  total_records: number;
  completed_records: number;
  progress: number;
  current_stage: string | null;
  summary: { records: number; correct: number; incorrect: number; unreadable?: number; accuracy: number | null; original_accuracy?: number | null; altered_accuracy?: number | null; twists?: unknown[] } & Partial<EditCounts> | null;
  edit: { provider: string; pack: string; photos: number; judge_address: string; judge_model: string } | null;
  error: string | null;
  created_at: string;
};
type RecordItem = {
  record_id: string;
  item_id: string;
  iteration: number;
  kind?: string;
  input_variant?: string;
  modality: Modality;
  question: string;
  answer: string;
  image_asset_id?: string;
  processed_image_url?: string | null;
  image_transform: string;
  model_output: string;
  prediction: string;
  correct: boolean | null;
};
export type RunEvent = {
  id: number;
  type: string;
  created_at: string;
  stage?: string;
  item_id?: string;
  iteration?: number;
  record?: RecordItem;
  completed_records?: number;
  total_records?: number;
  progress?: number;
  counts?: EditCounts;
  summary?: Run["summary"];
  error?: string;
};

const stageOrder = ["prepare", "validate", "inference", "scoring"];
const availableTwists = [
  ["typos", "Typos"],
  ["digits_as_words", "Digits as words"],
  ["arabic_digits", "Arabic digits"],
  ["spacing", "Spacing"],
  ["casing", "Casing"],
  ["rename_person", "Rename person"],
] as const;
const eventNames = [
  "run.created",
  "stage.started",
  "stage.completed",
  "stage.failed",
  "item.started",
  "item.completed",
  "picture.made",
  "run.completed",
  "run.failed",
];

async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = Array.isArray(body?.detail)
      ? body.detail.map((entry: { loc?: unknown[]; msg?: string }) => `${entry.loc?.at(-1)}: ${entry.msg}`).join("; ")
      : body?.detail;
    throw new Error(detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

async function loadRecords(id: string) {
  const records: RecordItem[] = [];
  while (true) {
    const page = await api<{ records: RecordItem[]; total: number }>(`/app/runs/${id}/records?limit=500&offset=${records.length}`);
    records.push(...page.records);
    if (!page.records.length || records.length >= page.total) return { records };
  }
}

function formatTime(value?: string) {
  if (!value) return "";
  return new Date(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function percent(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`;
}

function historyResult(item: Run) {
  if (!item.summary) return item.status;
  if (item.modality === "image_edit") return `${item.summary.usable} of ${item.summary.records} usable`;
  if (item.summary.altered_accuracy !== null && item.summary.altered_accuracy !== undefined) {
    return `${percent(item.summary.original_accuracy)} original · ${percent(item.summary.altered_accuracy)} altered`;
  }
  return percent(item.summary.accuracy);
}

function App() {
  const [modality, setModality] = useState<Modality>("text");
  const [endpoint, setEndpoint] = useState("http://127.0.0.1:8080/v1");
  const [model, setModel] = useState("qwen-local");
  const [apiKey, setApiKey] = useState("local");
  const [connection, setConnection] = useState<"idle" | "checking" | "connected" | "error">("idle");
  const [connectionMessage, setConnectionMessage] = useState("");
  const [datasetFile, setDatasetFile] = useState<File | null>(null);
  const [imageFiles, setImageFiles] = useState<File[]>([]);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [runsPerItem, setRunsPerItem] = useState(1);
  const [temperature, setTemperature] = useState(0);
  const [answerMode, setAnswerMode] = useState<"numeric" | "exact">("exact");
  const [imageTransform, setImageTransform] = useState("none");
  const [textTwists, setTextTwists] = useState<string[]>(availableTwists.map(([name]) => name));
  const [editForm, setEditForm] = useState<EditForm>(emptyEditForm);
  const [packs, setPacks] = useState<EditPack[]>([]);
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [records, setRecords] = useState<RecordItem[]>([]);
  const [history, setHistory] = useState<Run[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [activeView, setActiveView] = useState<"new" | "history">("new");

  const runEvents = useMemo(() => {
    const stages = new Map<string, "running" | "completed" | "failed">();
    for (const event of events) {
      if (event.type === "stage.started" && event.stage) stages.set(event.stage, "running");
      if (event.type === "stage.completed" && event.stage) stages.set(event.stage, "completed");
      if (event.type === "stage.failed" && event.stage) stages.set(event.stage, "failed");
      if (event.type === "run.failed" && run?.current_stage) stages.set(run.current_stage, "failed");
    }
    return stages;
  }, [events, run?.current_stage]);

  useEffect(() => {
    void refreshHistory();
  }, []);

  useEffect(() => {
    if (modality === "image_edit") void refreshPacks();
  }, [modality]);

  useEffect(() => {
    if (!run || !["pending", "running"].includes(run.status)) return;
    let closed = false;
    let source: EventSource | null = null;
    const connect = async () => {
      try {
        const [existing, freshRun, recordResponse] = await Promise.all([
          api<RunEvent[]>(`/app/runs/${run.id}/events`),
          api<Run>(`/app/runs/${run.id}`),
          loadRecords(run.id),
        ]);
        if (closed) return;
        setEvents(existing);
        setRun(freshRun);
        setRecords(recordResponse.records);
        const lastId = existing.at(-1)?.id ?? 0;
        source = new EventSource(`/app/runs/${run.id}/stream?after=${lastId}`);
        eventNames.forEach((name) =>
          source?.addEventListener(name, (message) => {
            const event = JSON.parse((message as MessageEvent).data) as RunEvent;
            setEvents((current) => current.some((entry) => entry.id === event.id) ? current : [...current, event]);
            setRun((current) => current?.id === run.id ? {
              ...current,
              status: current.status === "pending" && event.stage ? "running" : current.status,
              current_stage: event.type === "stage.started" ? event.stage ?? null : current.current_stage,
              completed_records: event.completed_records ?? current.completed_records,
              total_records: event.total_records ?? current.total_records,
              progress: event.progress ?? (event.total_records ? (event.completed_records ?? 0) / event.total_records : current.progress),
            } : current);
            if (event.type === "item.completed" && event.record) {
              setRecords((current) => current.some((record) => record.record_id === event.record?.record_id)
                ? current
                : [...current, event.record as RecordItem]);
            }
            if (event.type === "run.completed" || event.type === "run.failed") {
              void refreshRun(run.id);
              void refreshHistory();
            }
          }),
        );
        source.onerror = () => {
          if (source?.readyState === EventSource.CLOSED) setError("Live updates disconnected. Reopen this run to reconnect.");
        };
      } catch (reason) {
        if (!closed) setError(reason instanceof Error ? reason.message : "Could not connect to run events.");
      }
    };
    void connect();
    return () => {
      closed = true;
      source?.close();
    };
  }, [run?.id]);

  async function refreshHistory() {
    try {
      setHistory(await api<Run[]>("/app/runs"));
    } catch {
      // The API may not be started while the frontend is being previewed.
    }
  }

  async function refreshPacks() {
    try {
      const found = await api<EditPack[]>("/app/edit/packs");
      setPacks(found);
      setEditForm((current) => found.some((pack) => pack.name === current.pack)
        ? current
        : { ...current, pack: found[0]?.name ?? "" });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not list the packs.");
    }
  }

  function chooseModality(next: Modality) {
    if ((next === "image_edit") !== (modality === "image_edit")) {
      setConnection("idle");
      setConnectionMessage("");
    }
    setModality(next);
    setDataset(null);
  }

  function changeEditForm(changes: Partial<EditForm>) {
    setEditForm((current) => ({ ...current, ...changes }));
    if (!("pack" in changes || "photos" in changes)) {
      setConnection("idle");
      setConnectionMessage("");
    }
  }

  async function testEditConnection() {
    setConnection("checking");
    setConnectionMessage("");
    try {
      const result = await api<{ model_key_checked: boolean; judge_key_checked: boolean }>("/app/edit/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(editForm),
      });
      const unchecked = [!result.model_key_checked && "model", !result.judge_key_checked && "judge"].filter(Boolean);
      setConnection("connected");
      setConnectionMessage(unchecked.length
        ? `Servers answered, but the ${unchecked.join(" and ")} server has no model list, so its key is checked on the first call. No picture was made.`
        : "Model and judge answered. No picture was made.");
    } catch (reason) {
      setConnection("error");
      setConnectionMessage(reason instanceof Error ? reason.message : "Connection failed");
    }
  }

  async function startEditRun() {
    setBusy(true);
    setError("");
    try {
      const created = await api<Run>("/app/edit/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(editForm),
      });
      setRun(created);
      setRecords([]);
      setEvents([]);
      void refreshHistory();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not start the run.");
    } finally {
      setBusy(false);
    }
  }

  async function refreshRun(id: string) {
    try {
      const fresh = await api<Run>(`/app/runs/${id}`);
      setRun(fresh);
      const response = await loadRecords(id);
      setRecords(response.records);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not refresh run.");
    }
  }

  async function testConnection() {
    setConnection("checking");
    setConnectionMessage("");
    try {
      const result = await api<{ available_models: string[] }>("/app/models/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ address: endpoint, model, api_key: apiKey, modality }),
      });
      setConnection("connected");
      setConnectionMessage(result.available_models.length
        ? `Connected · ${result.available_models.length} model${result.available_models.length === 1 ? "" : "s"} advertised`
        : "Endpoint connected");
      if (modality === "image") setConnectionMessage("Endpoint connected · image payload support is checked on the first run");
    } catch (reason) {
      setConnection("error");
      setConnectionMessage(reason instanceof Error ? reason.message : "Connection failed");
    }
  }

  async function importDataset() {
    if (!datasetFile) {
      setError("Choose a dataset file first.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const uploadedNames = new Set<string>();
      if (modality === "image") {
        if (!imageFiles.length) throw new Error("Choose the image files referenced by your dataset.");
        for (const image of imageFiles) {
          const params = new URLSearchParams({ filename: image.name });
          await api(`/app/assets?${params}`, {
            method: "POST",
            headers: { "Content-Type": image.type || "application/octet-stream" },
            body: image,
          });
          uploadedNames.add(image.name);
        }
      }
      const type = datasetFile.name.toLowerCase().endsWith(".csv")
        ? "text/csv"
        : "application/x-ndjson";
      const params = new URLSearchParams({ name: datasetFile.name, modality });
      const imported = await api<Dataset>(`/app/datasets/import?${params}`, {
        method: "POST",
        headers: { "Content-Type": type },
        body: await datasetFile.text(),
      });
      setDataset(imported);
      setAnswerMode(modality === "text" && imported.numeric_answers ? "numeric" : "exact");
      setError("");
      setActiveView("new");
      void refreshHistory();
      if (modality === "image" && uploadedNames.size === 0) {
        throw new Error("No image assets were uploaded.");
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Dataset import failed.");
    } finally {
      setBusy(false);
    }
  }

  async function startRun() {
    if (!dataset) {
      setError("Import a dataset before starting a run.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const created = await api<Run>("/app/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: dataset.id,
          address: endpoint,
          model,
          api_key: apiKey,
          runs: runsPerItem,
          temperature,
          answer_mode: answerMode,
          image_transform: modality === "image" ? imageTransform : "none",
          text_twists: modality === "text" ? textTwists : [],
        }),
      });
      setRun(created);
      setRecords([]);
      setEvents([]);
      setActiveView("new");
      void refreshHistory();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not start the run.");
    } finally {
      setBusy(false);
    }
  }

  async function openHistoryRun(selected: Run) {
    setActiveView("history");
    setError("");
    setRun(selected);
    setRecords([]);
    setEvents([]);
    try {
      const [eventRows, recordResponse] = await Promise.all([
        api<RunEvent[]>(`/app/runs/${selected.id}/events`),
        loadRecords(selected.id),
      ]);
      setEvents(eventRows);
      setRecords(recordResponse.records);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not open this run.");
    }
  }

  const completed = run?.status === "completed";
  const running = run ? ["pending", "running"].includes(run.status) : false;
  const editing = modality === "image_edit";
  const connectButton = (ready: boolean, test: () => Promise<void>) => (
    <button className="button button-secondary connect-button" onClick={() => void test()} disabled={connection === "checking" || !ready}>
      {connection === "checking" ? <LoaderCircle className="spin" size={16} /> : connection === "connected" ? <CheckCircle2 size={16} /> : <Radio size={16} />}
      {connection === "checking" ? "Checking…" : connection === "connected" ? "Connected" : "Test connection"}
    </button>
  );
  const editReady = Boolean((editForm.provider !== "cloudflare" || editForm.account_id) && editForm.model
    && editForm.api_key && editForm.judge_address && editForm.judge_model && editForm.judge_key);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="/" aria-label="GHCI home">
          <span className="brand-mark"><Activity size={19} strokeWidth={2.5} /></span>
          <span><strong>GHCI</strong><small>MODEL WORKBENCH</small></span>
        </a>
        <div className="side-caption">WORKSPACE</div>
        <button className={`side-link ${activeView === "new" ? "selected" : ""}`} onClick={() => setActiveView("new")}>
          <Sparkles size={17} /> New evaluation
        </button>
        <button className={`side-link ${activeView === "history" ? "selected" : ""}`} onClick={() => { setActiveView("history"); void refreshHistory(); }}>
          <Clock3 size={17} /> Run history <span className="side-count">{history.length}</span>
        </button>
        <div className="sidebar-bottom">
          <span className="local-indicator" />
          <div><strong>Local workspace</strong><small>Runs stay on this machine</small></div>
          <ShieldCheck size={17} className="muted-icon" />
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-sep">/</span><strong>{activeView === "history" ? "Run history" : "New evaluation"}</strong></div>
          <div className="topbar-right"><span className="local-pill"><span /> Local only</span><button className="icon-button" title="Refresh run history" onClick={() => void refreshHistory()}><RefreshCw size={16} /></button></div>
        </header>

        <div className="content">
          {activeView === "history" && (
            <section className="history-panel">
              <div className="page-heading">
                <div><div className="eyebrow">YOUR WORKSPACE</div><h1>Run history</h1><p>Review previous evaluations and their saved results.</p></div>
                <button className="button button-secondary" onClick={() => setActiveView("new")}><Sparkles size={16} /> New evaluation</button>
              </div>
              {history.length === 0 ? <EmptyState title="No runs yet" body="Start an evaluation to see it appear here." /> : (
                <div className="history-list">
                  {history.map((item) => (
                    <button className="history-row" key={item.id} onClick={() => void openHistoryRun(item)}>
                      <span className={`status-dot ${item.status}`} />
                      <span className="history-main"><strong>{item.model}</strong><small>{modalityLabels[item.modality]} · {item.total_records} {item.modality === "image_edit" ? "pictures" : "iterations"} · {new Date(item.created_at).toLocaleString()}</small></span>
                      <span className="history-result">{historyResult(item)}</span>
                      <ArrowRight size={17} className="muted-icon" />
                    </button>
                  ))}
                </div>
              )}
              {run && <RunDetails run={run} events={events} records={records} stages={runEvents} />}
            </section>
          )}

          {activeView === "new" && (
            <>
              <div className="page-heading">
                <div><div className="eyebrow">MODEL EVALUATION</div><h1>See how your model responds.</h1><p>Connect a model, bring your own examples, and follow every evaluation stage.</p></div>
                <div className="heading-chip"><span className="pulse" /> TEXT + VISION</div>
              </div>

              <div className="stepper" aria-label="Evaluation workflow">
                <Step number="01" label="Connect model" done={connection === "connected"} active />
                <span className="step-line" />
                <Step number="02" label={editing ? "Choose photos" : "Import dataset"} done={editing ? Boolean(editForm.pack) : Boolean(dataset)} active={editing || Boolean(datasetFile || dataset)} />
                <span className="step-line" />
                <Step number="03" label="Run & inspect" done={completed} active={Boolean(run)} />
              </div>

              {error && <div className="alert alert-error" role="alert"><TriangleAlert size={18} /><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error"><X size={16} /></button></div>}

              <div className="setup-grid">
                <section className="panel model-panel">
                  <PanelTitle index="01" title="Connect your model" subtitle={editing ? "Choose the image-editing model and the AI judge that looks at its pictures." : "Use an OpenAI-compatible local or hosted endpoint."} icon={<Settings2 size={18} />} />
                  {editing ? <EditConnectionFields form={editForm} onChange={changeEditForm} button={connectButton(editReady, testEditConnection)} /> : <>
                  <div className="field-row">
                    <label className="field grow"><span>Endpoint URL</span><input value={endpoint} onChange={(event) => { setEndpoint(event.target.value); setConnection("idle"); }} placeholder="http://127.0.0.1:8080/v1" /></label>
                    <label className="field model-name"><span>Model name</span><input value={model} onChange={(event) => { setModel(event.target.value); setConnection("idle"); }} placeholder="model-id" /></label>
                  </div>
                  <div className="field-row">
                    <label className="field grow"><span>API key <em>optional for local models</em></span><input type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} autoComplete="off" /></label>
                    {connectButton(Boolean(endpoint && model), testConnection)}
                  </div>
                  </>}
                  {connectionMessage && <div className={`connection-note ${connection === "error" ? "bad" : "good"}`}><span className="status-dot" />{connectionMessage}</div>}
                  <div className="privacy-note"><ShieldCheck size={15} /><span>{editing ? "Your keys are used for this run only and are never saved. The photos are sent to the model's and the judge's provider." : "Your key is used for this run only. It is not saved in run history or manifests."}</span></div>
                </section>

                <section className="panel import-panel">
                  <PanelTitle index="02" title={editing ? "Choose your photos" : "Import your dataset"} subtitle={editing ? "Pick a pack of product photos and edit requests." : "Bring text questions or image-question pairs."} icon={<Upload size={18} />} />
                  <div className="modality-toggle" role="group" aria-label="Dataset modality">
                    <button className={modality === "text" ? "active" : ""} onClick={() => chooseModality("text")}><FileText size={16} /> Text</button>
                    <button className={modality === "image" ? "active" : ""} onClick={() => chooseModality("image")}><ImageIcon size={16} /> Image questions</button>
                    <button className={editing ? "active" : ""} onClick={() => chooseModality("image_edit")}><Sparkles size={16} /> Image editing</button>
                  </div>
                  {editing ? <EditPackFields form={editForm} packs={packs} onChange={changeEditForm} onRefresh={() => void refreshPacks()} /> : <>
                  {modality === "image" && (
                    <label className="dropzone compact-drop">
                      <input type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={(event) => setImageFiles(Array.from(event.target.files ?? []))} />
                      <FileImage size={19} />
                      <span><strong>{imageFiles.length ? `${imageFiles.length} image${imageFiles.length === 1 ? "" : "s"} selected` : "Choose image files"}</strong><small>PNG, JPEG, or WebP · 10 MB max each</small></span>
                    </label>
                  )}
                  <label className="dropzone">
                    <input type="file" accept=".jsonl,.ndjson,.json,.csv,application/json,text/csv" onChange={(event) => setDatasetFile(event.target.files?.[0] ?? null)} />
                    <span className="upload-icon"><Upload size={19} /></span>
                    <span><strong>{datasetFile?.name ?? "Choose a dataset file"}</strong><small>{datasetFile ? "Ready to import" : "JSONL or CSV · item_id, question, answer"}</small></span>
                    <span className="browse-link">Browse</span>
                  </label>
                  {modality === "image" && <p className="hint">Image CSV/JSONL needs an <code>image</code> column matching each uploaded filename.</p>}
                  <button className="button button-primary import-button" onClick={() => void importDataset()} disabled={busy || !datasetFile || (modality === "image" && !imageFiles.length)}>
                    {busy ? <LoaderCircle className="spin" size={16} /> : <Upload size={16} />} Import dataset
                  </button>
                  {dataset && <div className="dataset-ready"><CheckCircle2 size={17} /><span><strong>{dataset.name}</strong><small>{dataset.item_count} {dataset.modality} items ready</small></span><button onClick={() => setDataset(null)} aria-label="Remove imported dataset"><X size={16} /></button></div>}
                  {dataset?.items?.length ? <div className="dataset-preview"><strong>Sample preview</strong>{dataset.items.slice(0, 3).map((item) => <div className="preview-item" key={item.item_id}>{item.image_asset_id && <img src={`/app/assets/${item.image_asset_id}`} alt="" />}<span><b>{item.item_id}</b><small>{item.question}</small></span></div>)}</div> : null}
                  </>}
                </section>
              </div>

              <section className="panel run-config">
                <PanelTitle index="03" title="Configure your evaluation" subtitle={editing ? "Every picture the model makes is checked by code and by the judge." : "Each iteration sends one item to your selected model."} icon={<Play size={18} />} />
                {editing ? (
                  <div className="edit-start">
                    <p>{editForm.pack ? `Up to ${estimatedPictures(editForm, packs)} pictures and about as many judge calls. Your providers may charge for them.` : "Choose a pack to enable the test."}</p>
                    <button className="button button-primary start-button" onClick={() => void startEditRun()} disabled={busy || !editForm.pack || connection !== "connected" || running}>
                      {busy || running ? <LoaderCircle className="spin" size={17} /> : <Play size={17} fill="currentColor" />}
                      {running ? "Run in progress" : "Start image test"} <ArrowRight size={16} />
                    </button>
                  </div>
                ) : <div className="run-options">
                  <label className="field option-field"><span>Answer matching</span><select value={answerMode} onChange={(event) => setAnswerMode(event.target.value as "numeric" | "exact")}><option value="exact">Normalized text match</option><option value="numeric">Numeric answer</option></select><small>Choose how responses are scored</small></label>
                  <label className="field option-field"><span>Iterations per item</span><input type="number" min="1" max="20" value={runsPerItem} onChange={(event) => setRunsPerItem(Math.min(20, Math.max(1, Number(event.target.value))))} /><small>Repeated requests for response consistency</small></label>
                  <label className="field option-field"><span>Temperature</span><input type="number" min="0" max="2" step="0.1" value={temperature} onChange={(event) => setTemperature(Math.min(2, Math.max(0, Number(event.target.value))))} /><small>Sampling setting sent to the endpoint</small></label>
                  {modality === "image" ? (
                    <label className="field option-field"><span>Image transform</span><select value={imageTransform} onChange={(event) => setImageTransform(event.target.value)}><option value="none">Original image</option><option value="grayscale">Grayscale</option><option value="low_resolution">Low resolution (256px)</option></select><small>Compare how the model handles altered inputs</small></label>
                  ) : (
                    <label className="field option-field twist-option"><span>Text variations</span><details className="twist-picker"><summary>{textTwists.length ? `${textTwists.length} selected` : "Originals only"}</summary><div className="twist-menu">{availableTwists.map(([value, label]) => <label key={value}><input type="checkbox" checked={textTwists.includes(value)} onChange={(event) => setTextTwists((current) => event.target.checked ? [...current, value] : current.filter((twist) => twist !== value))} />{label}</label>)}</div></details><small>Passed variations are evaluated alongside originals.</small></label>
                  )}
                  <button className="button button-primary start-button" onClick={() => void startRun()} disabled={busy || !dataset || connection !== "connected" || running}>
                    {busy || running ? <LoaderCircle className="spin" size={17} /> : <Play size={17} fill="currentColor" />}
                    {running ? "Run in progress" : "Start evaluation"} <ArrowRight size={16} />
                  </button>
                </div>}
                {!editing && !dataset && <div className="run-helper">Import a dataset to enable evaluation. You can still test your endpoint first.</div>}
              </section>

              {run && <RunDetails run={run} events={events} records={records} stages={runEvents} />}

              <footer className="footer"><span>GHCI MODEL WORKBENCH</span><span>Runs and uploaded assets remain on this machine.</span></footer>
            </>
          )}
        </div>
      </main>
    </div>
  );
}

function Step({ number, label, done, active }: { number: string; label: string; done: boolean; active: boolean }) {
  return <div className={`step ${active ? "active" : ""} ${done ? "done" : ""}`}><span className="step-num">{done ? <Check size={13} /> : number}</span><span>{label}</span></div>;
}

function PanelTitle({ index, title, subtitle, icon }: { index: string; title: string; subtitle: string; icon: React.ReactNode }) {
  return <div className="panel-title"><span className="panel-icon">{icon}</span><div><div className="panel-overline">STEP {index}</div><h2>{title}</h2><p>{subtitle}</p></div></div>;
}

function EmptyState({ title, body }: { title: string; body: string }) {
  return <div className="empty-state"><div className="empty-icon"><Clock3 size={21} /></div><strong>{title}</strong><p>{body}</p></div>;
}

function RunDetails({ run, events, records, stages }: { run: Run; events: RunEvent[]; records: RecordItem[]; stages: Map<string, "running" | "completed" | "failed"> }) {
  const editing = run.modality === "image_edit";
  const order = editing ? ["prepare", "inference", "scoring"] : stageOrder;
  const labels = editing ? editStageLabels : stageLabels;
  const altered = run.summary?.altered_accuracy !== null && run.summary?.altered_accuracy !== undefined;
  const latest = events.at(-1);
  const statusText = run.status === "completed" ? "Evaluation complete" : run.status === "failed" ? "Evaluation failed" : run.status === "pending" ? "Waiting to start" : "Evaluation in progress";
  return (
    <section className="panel live-panel" aria-live="polite">
      <div className="live-heading">
        <div><div className="eyebrow">RUN MONITOR</div><h2>{statusText}</h2><p>{run.model} · {modalityLabels[run.modality]} · {run.completed_records} of {run.total_records} {!editing ? "iterations" : run.current_stage === "inference" ? "pictures made" : "pictures checked"}</p></div>
        <span className={`run-badge ${run.status}`}><span />{run.status}</span>
      </div>
      <div className="progress-track"><span style={{ width: `${Math.round(run.progress * 100)}%` }} /></div>
      <div className="progress-caption"><span>{run.current_stage ? `Current stage · ${labels[run.current_stage] ?? run.current_stage}` : latest?.type === "run.completed" ? "All stages complete" : "Preparing run"}</span><strong>{Math.round(run.progress * 100)}%</strong></div>
      <div className={`timeline ${editing ? "three" : ""}`}>
        {order.map((stage, index) => {
          const state = stages.get(stage) ?? (run.status === "failed" && run.current_stage === stage ? "failed" : undefined);
          return <div className={`timeline-step ${state ?? ""}`} key={stage}>
            <span className="timeline-icon">{state === "completed" ? <Check size={14} /> : state === "running" ? <LoaderCircle className="spin" size={14} /> : state === "failed" ? <X size={14} /> : <Circle size={8} fill="currentColor" />}</span>
            <div><strong>{labels[stage]}</strong><small>{state === "completed" ? "Complete" : state === "running" ? "In progress" : state === "failed" ? "Failed" : "Waiting"}</small></div>
            {index < order.length - 1 && <span className="timeline-connector" />}
          </div>;
        })}
      </div>
      {run.error && <div className="alert alert-error run-error"><TriangleAlert size={17} /><span>{run.error}</span></div>}
      {editing ? <EditRunDetails run={run} events={events} records={records as unknown as EditRecord[]} /> : <>
      {run.summary && <div className={`summary-strip ${altered ? "five" : ""}`}>
        <div><small>{altered ? "ORIGINAL ACCURACY" : "ACCURACY"}</small><strong>{percent(altered ? run.summary.original_accuracy : run.summary.accuracy)}</strong></div>
        {altered && <div><small>ALTERED ACCURACY</small><strong>{percent(run.summary.altered_accuracy)}</strong></div>}
        <div><small>CORRECT</small><strong>{run.summary.correct}</strong></div>
        <div><small>INCORRECT</small><strong>{run.summary.incorrect}</strong></div>
        <div><small>{run.summary.unreadable ? "UNREADABLE" : "ITERATIONS"}</small><strong>{run.summary.unreadable || run.summary.records}</strong></div>
      </div>}
      {run.status === "completed" && run.summary?.twists?.length ? <a className="report-link" href={`/app/runs/${run.id}/report?kind=html`} target="_blank" rel="noreferrer"><ArrowRight size={14} /> Open full robustness report</a> : null}
      <div className="records-heading"><div><h3>Item-by-item results</h3><p>Inspect the exact input, model response, and score for every iteration.</p></div><span>{records.length} results</span></div>
      {records.length === 0 ? <div className="records-empty"><LoaderCircle className={run.status === "running" ? "spin" : ""} size={18} /><span>{run.status === "failed" ? "No completed item results." : "Waiting for the first item…"}</span></div> : (
        <div className="record-list">
          {records.map((record) => <article className="record-card" key={record.record_id}>
            <div className="record-top">
              <div><span className="record-index">{record.item_id}</span><span className="iteration-pill">{record.kind ?? record.input_variant ?? "original"}</span><span className="iteration-pill">Iteration {record.iteration}</span></div>
              <span className={`score-pill ${record.correct === true ? "correct" : record.correct === false ? "incorrect" : "unreadable"}`}>{record.correct === true ? <CheckCircle2 size={14} /> : <TriangleAlert size={14} />}{record.correct === true ? "Correct" : record.correct === false ? "Incorrect" : "Unreadable"}</span>
            </div>
            <div className={`record-body ${record.modality === "image" ? "with-image" : ""}`}>
              {record.image_asset_id && <div className="record-images">
                <figure><img src={`/app/assets/${record.image_asset_id}`} alt={`Original image for ${record.item_id}`} /><figcaption>Original</figcaption></figure>
                {record.processed_image_url && record.image_transform !== "none" && <figure><img src={record.processed_image_url} alt={`Transformed image for ${record.item_id}`} /><figcaption>{record.image_transform.replace("_", " ")}</figcaption></figure>}
              </div>}
              <div className="record-copy"><div className="record-label">INPUT</div><p>{record.question}</p></div>
            </div>
            <div className="record-answer-grid"><div><div className="record-label">MODEL ANSWER</div><p>{record.prediction || "No answer returned"}</p></div><div><div className="record-label">EXPECTED</div><p>{record.answer}</p></div></div>
          </article>)}
        </div>
      )}
      </>}
    </section>
  );
}

const modalityLabels: Record<Modality, string> = { text: "text", image: "image questions", image_edit: "image editing" };

const editStageLabels: Record<string, string> = {
  prepare: "Prepare photos",
  inference: "Make pictures",
  scoring: "Check pictures",
};

const stageLabels: Record<string, string> = {
  prepare: "Prepare inputs",
  validate: "Validate dataset",
  inference: "Run model inference",
  scoring: "Score responses",
};

export default App;
