import React, { useState, useRef, useEffect, useMemo, useLayoutEffect } from 'react';
import { createPortal } from 'react-dom';
import { FileText, Trash2, Send, CheckCircle2, Moon, Sun, Copy, Edit2, AlertTriangle, X, Info, Settings, Cloud, HardDrive, Minus, Square, ExternalLink, RefreshCw, Circle, Lock, Download, ChevronDown, ChevronLeft, Filter, MoreVertical, Pencil, Eye, Layers, ZoomIn, ZoomOut, ChevronRight, Plus, Search, PanelLeftClose, PanelLeftOpen, FileSpreadsheet, Image as ImageIcon, Pin, PinOff, Folder } from 'lucide-react';
import { api, apiJson, getBackend, isDesktop } from './api';
import Logo from './Logo';
import { checkForUpdate, installUpdate, restartApp, DOWNLOAD_PAGE } from './updater';


// Must match the formats backend/parser.py can read (it rejects anything else).
const ACCEPTED_FILE_TYPES = [
  // documents, spreadsheets, presentations
  '.pdf', '.docx', '.txt', '.md', '.markdown', '.html', '.htm',
  '.xlsx', '.csv', '.tsv', '.pptx',
  // images (OCR)
  '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp',
  // code
  '.py', '.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.java', '.kt', '.kts', '.scala', '.go', '.rs',
  '.swift', '.c', '.h', '.cpp', '.cc', '.cxx', '.hpp', '.cs', '.php', '.rb', '.lua', '.pl', '.r',
  '.ex', '.exs', '.hs', '.sol', '.proto', '.ps1', '.sh', '.bash', '.zsh', '.sql', '.css', '.scss',
  // config and logs
  '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.conf', '.xml', '.properties', '.log',
  // ZIP: a folder, project or codebase; every readable file inside is indexed
  '.zip',
].join(',');

// Upload limits. The backend sends its real values from GET /limits; these are the fallback.
// "enforced" is false on a local setup (limits apply only when deployed on Render).
const DEFAULT_LIMITS = { enforced: true, max_file_mb: 10, max_image_mb: 10, max_files: 5, max_total_mb: 25, max_ocr_pages: 20, max_chunks: 1500 };
const MB = 1024 * 1024;
const IMAGE_EXT_RE = /\.(jpe?g|png|bmp|tiff?|webp)$/i;
const fmtMB = (bytes) => `${(bytes / MB).toFixed(1)} MB`;

// Real indexing progress: each stage of a background job covers part of the ring.
const STAGE_RANGE = {
  queued: [0, 0], parsing: [0.02, 0.1], reading: [0.02, 0.15], ocr: [0.15, 0.6], pictures: [0.1, 0.3], describing: [0.3, 0.65],
  embedding: [0.6, 0.95], saving: [0.95, 0.98], reused: [0.9, 0.98], done: [1, 1], failed: [1, 1],
};
const jobFraction = (job) => {
  const [from, to] = STAGE_RANGE[job.stage] || [0, 0];
  const part = job.total ? Math.min(1, job.done / job.total) : 0;
  return from + (to - from) * part;
};
// Local AI memory estimate (GB) while answering: model weights (4-bit, as Ollama downloads them)
// + context-window cache per 1K tokens + ~0.5 GB working memory. Used to warn on small computers.
// sees: also reads photos, so it can be its own image model (one model for everything)
const OLLAMA_CHAT_MODELS = [
  { id: 'qwen3.5:4b', label: 'Qwen 3.5 4B', note: 'thinks, reads photos too', weights: 3.4, cachePer1k: 0.05, sees: true, thinks: true },
  { id: 'qwen3.5:9b', label: 'Qwen 3.5 9B', note: 'thinks, reads photos too, for 16 GB or more', weights: 6.6, cachePer1k: 0.07, sees: true, thinks: true },
  { id: 'gemma4:12b', label: 'Gemma 4 12B', note: 'thinks, reads photos too, for 16 GB or more', weights: 7.7, cachePer1k: 0.10, sees: true, thinks: true },
];
// DocuMind's default local models: Qwen 3.5 4B also reads the images (Vision "Same as LLM").
const DEFAULT_LOCAL_MODELS = ['qwen3.5:4b', 'embeddinggemma:300m'];
// DocuMind's Models List, from the engine (GET /ollama/models). Until it arrives, the lists here are used.
let MODEL_CATALOG = [];
const setModelCatalog = (models) => { MODEL_CATALOG = models || []; };
const catalogFind = (id, category) => MODEL_CATALOG.find(m => m.id === id && (!category || m.category === category));
// Models that can reason before answering (DocuMind's Thinking setting applies to them).
const canThink = (id) => {
  const m = MODEL_CATALOG.find(x => x.id === id);
  if (m) return !!m.thinking;
  return /thinking|^qwen3\.5|^qwen3:|^gemma4|deepseek-r1|gpt-oss|magistral/i.test(id || '');
};
const seesImages = (id) => {
  const m = MODEL_CATALOG.find(x => x.id === id && (x.vision || x.category === 'vision'));
  return !!m || /^(qwen3\.5|qwen3-vl|gemma3:(4|12|27)b|gemma4|llava|llama3\.2-vision|mistral-small3)/i.test(id || '');
};
// Separate image model, for chat models that can't read photos. DocuMind loads one model at a time.
const OLLAMA_VISION_MODELS = [
  { id: 'qwen3-vl:4b-thinking', label: 'Qwen3-VL 4B Thinking', note: 'reasons about images', weights: 3.3, cachePer1k: 0.14, thinks: true },
];
// The image model's window: 4K on 8 GB computers (one photo per question), 8K otherwise.
// The vision model's own window (a separate vision model; "Same as LLM" uses the LLM's window).
const visionContext = (form) => Number((form && form.ollama_vision_context) || 8192);
const VISION_CONTEXT_OPTIONS = [
  { id: '8192', label: '8K tokens', note: 'enough for one picture and its description' },
  { id: '16384', label: '16K tokens', note: 'more room for questions about several photos' },
  { id: '32768', label: '32K tokens', note: 'most room, uses more memory' },
];
const CONTEXT_OPTIONS = [
  { id: '16384', label: '16K tokens', note: 'reads all matching passages' },
  { id: '32768', label: '32K tokens', note: 'reads more of long documents, uses more memory' },
  { id: '65536', label: '64K tokens', note: 'reads about 75 pages at once; on 16 GB, set Vision to Same as LLM' },
  { id: '131072', label: '128K tokens', note: 'reads about 150 pages at once; needs 32 GB of memory or more' },
  { id: '262144', label: '256K tokens', note: 'reads about 300 pages at once; needs 64 GB of memory or more' },
];
const estimateMemoryGB = (modelId, context) => {
  const c = MODEL_CATALOG.find(x => x.id === modelId && x.weights_gb);
  if (c) return c.weights_gb + (c.cache_per_1k_gb || 0) * (Number(context) / 1024) + 0.5;
  const m = [...OLLAMA_CHAT_MODELS, ...OLLAMA_VISION_MODELS].find(x => x.id === modelId);
  if (!m) return null;
  return m.weights + m.cachePer1k * (Number(context) / 1024) + 0.5;
};
const newSessionId = () => (window.crypto?.randomUUID ? window.crypto.randomUUID() : `s-${Date.now()}-${Math.random()}`);

// Custom Tooltip Component
function FileTooltip({ text, children }) {
  const [isVisible, setIsVisible] = useState(false);
  const [coords, setCoords] = useState({ top: 0, left: 0 });
  const triggerRef = useRef(null);

  const handleMouseEnter = () => {
    if (triggerRef.current) {
      const rect = triggerRef.current.getBoundingClientRect();
      setCoords({
        top: rect.top + rect.height / 2,
        left: rect.right + 12
      });
      setIsVisible(true);
    }
  };

  const handleMouseLeave = () => {
    setIsVisible(false);
  };

  return (
    <>
      <div 
        ref={triggerRef}
        onMouseEnter={handleMouseEnter}
        onMouseLeave={handleMouseLeave}
        className="w-full"
      >
        {children}
      </div>

      {isVisible && createPortal(
        <div 
          className="fixed z-[9999] -translate-y-1/2 pointer-events-none"
          style={{ top: coords.top, left: coords.left }}
        >
          <div className="bg-gray-900/95 dark:bg-gray-700/95 backdrop-blur-sm text-white text-xs py-1.5 px-3 rounded-lg shadow-2xl whitespace-nowrap border border-gray-700 dark:border-gray-600">
            {text}
          </div>
        </div>,
        document.body
      )}
    </>
  );
}

// Custom Toast Notification Component
function Toast({ message, type, onClose }) {
  const [isVisible, setIsVisible] = useState(false);

  useEffect(() => {
    requestAnimationFrame(() => setIsVisible(true));
    const timer = setTimeout(() => {
      setIsVisible(false);
      setTimeout(onClose, 300);
    }, 3500);
    return () => clearTimeout(timer);
  }, [onClose]);

  const isError = type === 'error';

  return createPortal(
    <div 
      className={`fixed top-16 left-1/2 -translate-x-1/2 z-[9999] transition-all duration-300 ease-in-out ${
        isVisible ? 'opacity-100 translate-y-0' : 'opacity-0 -translate-y-4'
      }`}
    >
      <div className={`flex items-center gap-3 px-4 py-3 rounded-xl shadow-2xl border backdrop-blur-md ${
        isError 
          ? 'bg-red-50/95 dark:bg-red-900/90 border-red-200 dark:border-red-800 text-red-800 dark:text-red-200' 
          : 'bg-green-50/95 dark:bg-green-900/90 border-green-200 dark:border-green-800 text-green-800 dark:text-green-200'
      }`}>
        {isError ? <AlertTriangle className="w-5 h-5 shrink-0" /> : <CheckCircle2 className="w-5 h-5 shrink-0" />}
        <p className="text-sm font-medium">{message}</p>
        <button onClick={() => { setIsVisible(false); setTimeout(onClose, 300); }} className="ml-2 hover:opacity-70 transition-opacity">
          <X className="w-4 h-4" />
        </button>
      </div>
    </div>,
    document.body
  );
}

// Desktop window chrome. macOS keeps its own close/minimise/zoom buttons, drawn over our header
// (tauri.macos.conf.json: titleBarStyle "Overlay"); Windows and Linux have no system title bar
// (decorations: false), so DocuMind draws these buttons itself.
const isMacOS = typeof navigator !== 'undefined' && /Mac/i.test(navigator.platform || navigator.userAgent);
const drawsOwnWindowControls = isDesktop && !isMacOS;

function WindowControls() {
  const call = async (action) => {
    const { getCurrentWindow } = await import('@tauri-apps/api/window');
    const win = getCurrentWindow();
    if (action === 'minimize') await win.minimize();
    if (action === 'maximize') await win.toggleMaximize();
    if (action === 'close') await win.close();
  };
  const base = "w-11 h-8 flex items-center justify-center rounded-md text-gray-500 dark:text-gray-400 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500";
  return (
    <div className="flex items-center gap-0.5 pl-2 ml-1 border-l border-gray-200 dark:border-gray-800">
      <button aria-label="Minimize" title="Minimize" onClick={() => call('minimize')}
              className={`${base} hover:bg-gray-200 dark:hover:bg-gray-800`}><Minus className="w-4 h-4" /></button>
      <button aria-label="Maximize" title="Maximize" onClick={() => call('maximize')}
              className={`${base} hover:bg-gray-200 dark:hover:bg-gray-800`}><Square className="w-3.5 h-3.5" /></button>
      <button aria-label="Close" title="Close" onClick={() => call('close')}
              className={`${base} hover:bg-red-600 hover:text-white dark:hover:bg-red-600`}><X className="w-4 h-4" /></button>
    </div>
  );
}

// Opens a web page in the user's browser (desktop: through the app shell, which only allows
// a few known sites).
const openLink = async (url) => {
  if (isDesktop) {
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      await invoke('open_link', { url });
      return;
    } catch { /* fall through */ }
  }
  window.open(url, '_blank', 'noopener,noreferrer');
};

// "Report a problem": opens a GitHub issue in the browser, pre-filled with facts that help fix
// it (version, computer, AI mode, the error). Never documents, chats, file names or API keys,
// and nothing is sent until the user reviews it and clicks Submit on GitHub.
const REPORT_URL = 'https://github.com/harshsatbhai/DocuMind/issues/new';
// "Send feedback": an anonymous Google Form (one response per person; no email collected).
const FEEDBACK_URL = 'https://forms.gle/YP5ZdeRf3WjQjMK27';

const describeComputer = () => {
  const ua = navigator.userAgent || '';
  if (/Mac/i.test(ua)) return 'macOS';
  if (/Windows/i.test(ua)) return 'Windows';
  if (/Linux/i.test(ua)) return 'Linux';
  return 'Unknown';
};

async function reportProblem({ title = '', error = '' } = {}) {
  let version = 'unknown';
  try {
    if (isDesktop) {
      const { getVersion } = await import('@tauri-apps/api/app');
      version = await getVersion();
    } else {
      version = 'web';
    }
  } catch { /* keep "unknown" */ }
  let computer = describeComputer();
  let aiMode = '';
  try {
    const { ok, data } = await apiJson('/settings');
    if (ok && data) {
      if (data.ram_gb) computer += `, ${Math.round(data.ram_gb)} GB memory`;
      aiMode = data.provider === 'nvidia'
        ? `Online (NVIDIA), image analysis ${data.nvidia_vision || 'on'}, hide secrets ${data.redact_secrets || 'on'}`
        : `Offline (Ollama): ${data.ollama_chat_model}, ${data.ollama_context} context, image model ${data.ollama_vision_model}, ${data.ollama_embed_model}`;
    }
  } catch { /* the engine may not be running (startup errors) */ }
  const params = new URLSearchParams({
    template: 'bug_report.yml',
    title: `[Problem] ${title}`.trim(),
    version,
    system: computer,
    'ai-mode': aiMode,
    error: String(error || '').slice(0, 1500),
  });
  openLink(`${REPORT_URL}?${params.toString()}`);
}

function CopyCommand({ text }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex items-center gap-2 mt-1">
      <code className="flex-1 min-w-0 px-2 py-1.5 rounded-md bg-gray-900 text-gray-100 text-xs overflow-x-auto whitespace-nowrap">{text}</code>
      <button type="button"
              onClick={async () => { try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { /* ignore */ } }}
              className="shrink-0 px-2 py-1.5 text-xs font-medium rounded-md bg-gray-100 dark:bg-gray-700 text-gray-700 dark:text-gray-200 hover:bg-gray-200 focus:outline-none">
        {copied ? 'Copied' : 'Copy'}
      </button>
    </div>
  );
}

const StepState = ({ done }) => done
  ? <CheckCircle2 className="w-4 h-4 text-green-600 dark:text-green-400 shrink-0 mt-0.5" aria-label="Done" />
  : <Circle className="w-4 h-4 text-gray-400 shrink-0 mt-0.5" aria-label="To do" />;

// Approximate download sizes (GB) for the setup checklist.
const MODEL_DOWNLOAD_GB = { 'nomic-embed-text': 0.3, 'embeddinggemma:300m': 0.6, 'qwen3-embedding:0.6b': 0.6, 'mxbai-embed-large': 0.7,
  'qwen3.5:4b': 3.4, 'qwen3.5:9b': 6.6, 'gemma4:12b': 7.7, 'deepseek-r1:14b': 9, 'magistral:24b': 14, 'gpt-oss:20b': 14,
  'gemma4:26b': 17, 'qwen3.5:27b': 17, 'deepseek-r1:32b': 20, 'qwen3.5:35b': 22,
  'qwen3-vl:2b-thinking': 1.9, 'qwen3-vl:4b-thinking': 3.3, 'qwen3-vl:8b-thinking': 6.2, 'qwen3-vl:30b-a3b-thinking': 20 };

// Offline setup, without Terminal: 1. Download Ollama (or Start Ollama), 2. Download models.
// DocuMind watches for Ollama by itself, and the models are downloaded by Ollama with progress.
const IS_WINDOWS = navigator.userAgent.includes('Windows');
const OLLAMA_INSTALL = IS_WINDOWS ? 'irm https://ollama.com/install.ps1 | iex' : 'curl -fsSL https://ollama.com/install.sh | sh';
const modelRole = (id) => {
  const c = catalogFind(id);
  if (c) return c.category === 'embedding' ? 'Embedding model' : c.category === 'vision' ? 'Vision model' : (c.vision ? 'LLM and vision model' : 'LLM');
  return /embed/i.test(id) ? 'Embedding model' : (/^qwen3\.5/i.test(id) ? 'LLM and vision model' : (/-vl|vision/i.test(id) ? 'Vision model' : 'LLM'));
};
const ROLE_ORDER = { 'LLM and vision model': 0, 'LLM': 0, 'Vision model': 1, 'Embedding model': 2 };
const byRole = (a, b) => ROLE_ORDER[modelRole(a)] - ROLE_ORDER[modelRole(b)];

const formatBytes = (n) => n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(0, Math.round(n / 1e6))} MB`;
function formatTimeLeft(seconds) {
  if (seconds == null) return 'Working out the time left…';
  if (seconds < 60) return 'Less than a minute left';
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `About ${minutes} minute${minutes === 1 ? '' : 's'} left`;
  const h = Math.floor(minutes / 60), m = minutes % 60;
  return `About ${h} hour${h === 1 ? '' : 's'}${m ? ` ${m} min` : ''} left`;
}

function ModelProgress({ item }) {
  const pct = item.total ? Math.min(100, Math.round((item.completed / item.total) * 100)) : 0;
  const status = {
    waiting: 'Waiting',
    downloading: `${formatBytes(item.completed)} of ${formatBytes(item.total)}`,
    verifying: 'Checking the download…',
    done: 'Downloaded',
    cancelled: item.completed ? `Paused at ${formatBytes(item.completed)}` : 'Not downloaded',
    error: "Didn't finish",
  }[item.status] || '';
  const done = item.status === 'done';
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-xs">
        <span className="font-medium text-gray-800 dark:text-gray-200 truncate">
          {modelRole(item.model)}: <span className="font-normal text-gray-500 dark:text-gray-400">{item.model.replace(':', ' ')}</span>
        </span>
        <span className={`shrink-0 tabular-nums ${done ? 'text-green-700 dark:text-green-400' : 'text-gray-500 dark:text-gray-400'}`}>
          {done && <CheckCircle2 className="inline w-3.5 h-3.5 mr-1 -mt-0.5" aria-hidden="true" />}{status}
        </span>
      </div>
      <div className="mt-1.5 h-2 rounded-full bg-gray-100 dark:bg-gray-700 overflow-hidden" role="progressbar"
           aria-label={`${modelRole(item.model)} download`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={done ? 100 : pct}>
        <div className={`h-full rounded-full transition-[width] duration-500 ${done ? 'bg-green-500' : item.status === 'error' ? 'bg-red-400' : 'bg-blue-600'}`}
             style={{ width: `${done ? 100 : pct}%` }} />
      </div>
    </div>
  );
}

// The embedding model gets ready on its own; this line shows how far it is.
function EmbeddingStatus({ emb }) {
  const name = catalogFind(emb.model)?.label || emb.model;
  const pct = emb.total ? Math.min(99, Math.round((emb.completed / emb.total) * 100)) : 0;
  const text = {
    waiting: `${name} downloads and loads by itself once Ollama is running.`,
    downloading: `Downloading ${name} in the background${pct ? ` (${pct}%)` : ''}…`,
    loading: `Loading ${name}…`,
    ready: `${name} is downloaded and loaded.`,
    error: emb.error || `${name} couldn't be set up.`,
  }[emb.status] || '';
  return (
    <li className="flex gap-3">
      <StepState done={emb.status === 'ready'} />
      <div className="flex-1 min-w-0">
        <div>Embedding model</div>
        <p className={`mt-1 text-xs ${emb.status === 'error' ? 'text-red-700 dark:text-red-400' : 'text-gray-500 dark:text-gray-400'}`} aria-live="polite">{text}</p>
      </div>
    </li>
  );
}

function OllamaSetup({ test, busy, onCheck, chosen }) {
  const [setup, setSetup] = useState(null);          // {installed, running, download}
  const [starting, setStarting] = useState(false);
  const [problem, setProblem] = useState('');
  const wasRunning = useRef(false);
  const wasDownloading = useRef(false);
  const wasEmbBusy = useRef(false);

  const models = (test && test.models) || [];
  // the embedding model downloads and loads by itself: "Download models" is for the LLM and vision model
  const isEmbed = (m) => modelRole(m) === 'Embedding model';
  const missing = models.filter(m => !m.installed && !isEmbed(m.model)).map(m => m.model).sort(byRole);
  const emb = setup && setup.embedding;
  const running = !!(setup ? setup.running : (test && test.provider === 'ollama' && test.code !== 'ollama_unreachable'));
  const installed = !!(setup && setup.installed) || running;
  const dl = setup && setup.download;
  const downloading = !!(dl && dl.running);
  const modelsReady = running && test && test.provider === 'ollama' && test.code !== 'ollama_unreachable' && missing.length === 0;
  const ready = running && modelsReady;
  // before Ollama answers, the models chosen below (or the defaults) are the ones to download
  const toGet = (models.length ? missing : (chosen && chosen.length ? chosen : DEFAULT_LOCAL_MODELS)).filter(m => !isEmbed(m)).sort(byRole);
  const sizeGB = Math.max(1, Math.round(toGet.reduce((sum, m) => sum + (catalogFind(m)?.download_gb ?? MODEL_DOWNLOAD_GB[m] ?? 5), 0)));
  const shell = IS_WINDOWS ? 'PowerShell' : 'Terminal';

  // Watch for Ollama and the download: every 3 s, or every second while downloading.
  useEffect(() => {
    let stop = false, timer = null;
    const poll = async () => {
      const { ok, data } = await apiJson('/ollama/setup').catch(() => ({ ok: false }));
      if (stop) return;
      if (ok) {
        setSetup(data);
        // Ollama just appeared, or a download just finished: refresh the model checklist
        if (data.running && !wasRunning.current) onCheck();
        const nowDownloading = !!(data.download && data.download.running);
        if (wasDownloading.current && !nowDownloading) onCheck();
        wasRunning.current = !!data.running;
        wasDownloading.current = nowDownloading;
        const embBusy = !!(data.embedding && ['downloading', 'loading'].includes(data.embedding.status));
        if (wasEmbBusy.current && !embBusy) onCheck();
        wasEmbBusy.current = embBusy;
      }
      timer = setTimeout(poll, (ok && ((data.download && data.download.running) || wasEmbBusy.current)) ? 1000 : 3000);
    };
    poll();
    return () => { stop = true; clearTimeout(timer); };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // A different model chosen below: check again, so the download list matches the new choice.
  const chosenKey = (chosen || []).join(',');
  const firstChoice = useRef(true);
  useEffect(() => {
    if (firstChoice.current) { firstChoice.current = false; return undefined; }
    const t = setTimeout(onCheck, 400);
    return () => clearTimeout(t);
  }, [chosenKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const startOllama = async () => {
    setStarting(true); setProblem('');
    const { data } = await apiJson('/ollama/start', { method: 'POST' });
    setStarting(false);
    if (!data.ok) setProblem(data.message || "Ollama didn't start.");
  };
  const downloadModels = async () => {
    setProblem('');
    const { ok, data } = await apiJson('/ollama/pull', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ models: toGet }),
    });
    if (!ok) { setProblem(data.detail || "The download couldn't start."); return; }
    wasDownloading.current = true;
    setSetup(prev => ({ ...(prev || {}), download: data }));
  };
  const cancel = () => apiJson('/ollama/pull/cancel', { method: 'POST' });

  const primary = "inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:bg-gray-200 disabled:text-gray-500 dark:disabled:bg-gray-700 dark:disabled:text-gray-400 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2";
  // progress rows: while downloading, or for a paused or failed download of the models still needed
  const sameModels = dl && dl.models && toGet.every(m => dl.models.some(d => d.model === m));
  const shownItems = dl && dl.models && (downloading || (sameModels && (dl.cancelled || dl.error))) ? dl.models : null;

  return (
    <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-5 mb-6">
      <div className="flex items-center justify-between gap-2 mb-4">
        <strong className="text-sm text-gray-900 dark:text-gray-100">{ready ? 'Offline AI is ready' : 'Set up offline AI'}</strong>
        {!ready && (
          <button type="button" onClick={onCheck} disabled={busy}
                  className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline disabled:opacity-50 focus:outline-none">
            <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} /> {busy ? 'Checking…' : 'Check again'}
          </button>
        )}
      </div>

      {!test && !setup ? (
        <p className="text-sm text-gray-500">Looking for Ollama…</p>
      ) : (
        <ol className="space-y-6 text-sm text-gray-700 dark:text-gray-300">
          {/* Step 1: Ollama */}
          <li className="flex gap-3">
            <StepState done={running} />
            <div className="flex-1 min-w-0">
              {running ? 'Ollama is installed and running.' : installed ? (
                <>
                  <p>Ollama is installed but not running.</p>
                  <button type="button" onClick={startOllama} disabled={starting} className={`${primary} mt-3`}>
                    {starting && <RefreshCw className="w-4 h-4 animate-spin" />}{starting ? 'Starting Ollama…' : 'Start Ollama'}
                  </button>
                </>
              ) : (
                <>
                  <p>Download Ollama, the free app that runs the AI on this computer. Install it like any other app.</p>
                  <button type="button" onClick={() => openLink('https://ollama.com/download')} className={`${primary} mt-3`}>
                    <Download className="w-4 h-4" /> Download Ollama
                  </button>
                  <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">DocuMind notices by itself when Ollama is ready.</p>
                </>
              )}
            </div>
          </li>

          {/* Step 2: models */}
          <li className="flex gap-3">
            <StepState done={modelsReady} />
            <div className="flex-1 min-w-0">
              {modelsReady && !downloading ? 'Your models are downloaded.' : (
                <>
                  <p>Download the models (one time, about {sizeGB} GB).</p>
                  {shownItems && (
                    <div className="mt-3 space-y-3">
                      {[...shownItems].sort((a, b) => byRole(a.model, b.model)).map(item => <ModelProgress key={item.model} item={item} />)}
                    </div>
                  )}
                  {downloading ? (
                    <div className="mt-3 flex items-center justify-between gap-3">
                      <span className="text-xs text-gray-600 dark:text-gray-300" aria-live="polite">
                        {formatTimeLeft(dl.eta_seconds)}{dl.speed > 0 ? ` (${formatBytes(dl.speed)}/s)` : ''}
                      </span>
                      <button type="button" onClick={cancel}
                              className="px-3 py-1.5 text-xs font-medium rounded-lg border border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-red-50 hover:text-red-700 hover:border-red-200 dark:hover:bg-red-900/20 focus:outline-none">
                        Cancel download
                      </button>
                    </div>
                  ) : (
                    <>
                      {sameModels && dl.error && <p className="mt-3 text-xs rounded-lg p-2 text-red-700 dark:text-red-400 bg-red-50 dark:bg-red-900/20">{dl.error}</p>}
                      <button type="button" onClick={downloadModels} disabled={!running} className={`${primary} mt-3`}>
                        <Download className="w-4 h-4" />
                        {sameModels && (dl.cancelled || dl.error) ? 'Continue download' : 'Download models'}
                      </button>
                      {!running && <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">Available after Ollama is {installed ? 'started' : 'installed'}.</p>}
                      {!shownItems && (
                        <div className="mt-3 text-xs leading-relaxed text-gray-500 dark:text-gray-400">
                          <div>Ollama installs:</div>
                          {toGet.map(m => <div key={m}>{modelRole(m)}: {m.replace(':', ' ')}</div>)}
                        </div>
                      )}
                    </>
                  )}
                </>
              )}
            </div>
          </li>
          {emb && emb.model && emb.status !== 'idle' && <EmbeddingStatus emb={emb} />}
        </ol>
      )}

      {problem && <p className="mt-4 text-xs rounded-lg p-2 text-red-700 dark:text-red-400 bg-red-50 dark:bg-red-900/20">{problem}</p>}

      {!ready && (
        <details className="mt-5 text-xs text-gray-500 dark:text-gray-400">
          <summary className="cursor-pointer select-none hover:text-gray-700 dark:hover:text-gray-200">Prefer {shell}?</summary>
          <div className="mt-3 space-y-3">
            <div>Check whether Ollama is installed:<CopyCommand text="ollama --version" /></div>
            <div>Install Ollama (skip if already installed):<CopyCommand text={OLLAMA_INSTALL} /></div>
            <div>Download the models:<CopyCommand text={toGet.map(m => `ollama pull ${m}`).join(' && ')} /></div>
          </div>
        </details>
      )}
    </div>
  );
}

// Online AI: how to get an NVIDIA API key, paste it, done.
const NVIDIA_KEY_PATTERN = /^nvapi-[A-Za-z0-9_-]{20,}$/;
const THINKING_OPTIONS = [
  { id: 'auto', label: 'Auto', note: 'thinks for questions that need it (analyze, compare, calculate, check)' },
  { id: 'on', label: 'Always', note: 'thinks before every answer; slower' },
  { id: 'off', label: 'Off', note: 'answers straight away' },
];
// Filter for the LLM list: all models, text-only models, or models that also read images.
const LLM_FILTERS = [
  { id: 'all', label: 'All models' },
  { id: 'text', label: 'Text only' },
  { id: 'image', label: 'Text + Image' },
];
function LlmFilter({ value, onChange }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const away = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    const esc = (e) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', away);
    document.addEventListener('keydown', esc);
    return () => { document.removeEventListener('mousedown', away); document.removeEventListener('keydown', esc); };
  }, [open]);
  const active = value !== 'all';
  return (
    <span ref={ref} className="relative inline-flex">
      <button type="button" onClick={() => setOpen(o => !o)} aria-haspopup="menu" aria-expanded={open}
              title={active ? `Showing: ${LLM_FILTERS.find(f => f.id === value).label}` : 'Filter models'}
              className={`p-1 rounded-md transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${active
                ? 'text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/30' : 'text-gray-400 hover:text-gray-700 dark:hover:text-gray-200 hover:bg-gray-100 dark:hover:bg-gray-800'}`}>
        <Filter className="w-3.5 h-3.5" />
      </button>
      {open && (
        <span role="menu" className="absolute left-0 top-full mt-1 z-20 w-40 rounded-xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 shadow-lg p-1">
          {LLM_FILTERS.map(f => (
            <button key={f.id} type="button" role="menuitemradio" aria-checked={value === f.id}
                    onClick={() => { onChange(f.id); setOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-xs text-left font-normal transition-colors ${value === f.id
                      ? 'text-blue-700 dark:text-blue-300 bg-blue-50 dark:bg-blue-900/30' : 'text-gray-700 dark:text-gray-200 hover:bg-gray-100 dark:hover:bg-gray-700'}`}>
              {f.label}
              {value === f.id && <CheckCircle2 className="w-3.5 h-3.5" />}
            </button>
          ))}
        </span>
      )}
    </span>
  );
}

// Thinking depth: how many reasoning tokens an answer may use. Deeper needs a bigger window, because
// the reasoning shares it with the document text (Deep from 32K, Maximum from 64K).
const DEPTH_OPTIONS = [
  { id: '4096', label: 'Standard', note: 'up to 4K reasoning tokens', window: 0 },
  { id: '8192', label: 'Deep', note: 'up to 8K reasoning tokens', window: 32768 },
  { id: '16384', label: 'Maximum', note: 'up to 16K reasoning tokens', window: 65536 },
];
const kTokens = (n) => `${Math.round(n / 1024)}K`;
function ThinkingPicker({ value, onChange, field, model, recommended, depth, onDepth, window: win, pending }) {
  const able = !model || canThink(model);
  const fits = (o) => !win || win >= o.window;
  const wanted = DEPTH_OPTIONS.find(o => o.id === String(depth || '4096')) || DEPTH_OPTIONS[0];
  const used = [...DEPTH_OPTIONS].reverse().find(o => Number(o.id) <= Number(wanted.id) && fits(o)) || DEPTH_OPTIONS[0];
  return (
    <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-4">
      <div>
        <span className="text-sm font-medium text-gray-800 dark:text-gray-200">Thinking</span>
        <ListBox className={field} value={value || 'auto'} onChange={onChange} label="Thinking">
          {THINKING_OPTIONS.map(o => <option key={o.id} value={o.id}>{o.label}{o.id === recommended ? ' (recommended)' : ''}</option>)}
        </ListBox>
      </div>
      {able && value !== 'off' && onDepth && (
        <div className="mt-3">
          <span className="text-sm font-medium text-gray-800 dark:text-gray-200">Thinking depth</span>
          <ListBox className={field} value={wanted.id} onChange={onDepth} label="Thinking depth">
            {DEPTH_OPTIONS.map(o => (
              <option key={o.id} value={o.id} disabled={!fits(o)}>
                {o.label} {kTokens(Number(o.id))}{o.id === '4096' ? ' (recommended)' : ''}{fits(o) ? '' : ` (needs a ${kTokens(o.window)} window)`}
              </option>
            ))}
          </ListBox>
          {used.id !== wanted.id && (
            <span className="block mt-1 text-xs text-amber-700 dark:text-amber-400">
              With the {kTokens(win)} window, DocuMind uses {used.label} ({used.note}).
            </span>
          )}
        </div>
      )}
      <span className="block mt-2 text-xs text-gray-500 dark:text-gray-400">
        {able
          ? 'The AI reasons before answering, for deeper analysis. Deeper thinking leaves less room for document text. Pictures are never thought about deeply while documents are indexed.'
          : `${model} can't think, so this has no effect. Choose a thinking LLM to use it.`}
        {pending && <span className="block mt-1 font-medium text-blue-600 dark:text-blue-400">Save to apply this change.</span>}
      </span>
    </div>
  );
}

function NvidiaSettings({ form, setForm, test, busy, onTest }) {
  const key = (form.nvidia_api_key || '').trim();
  const typedKey = key.length > 0;
  const looksRight = NVIDIA_KEY_PATTERN.test(key);
  const hasKey = form.nvidia_key_set || typedKey;
  // Test the key as soon as a complete one is pasted.
  useEffect(() => {
    if (!looksRight) return;
    const t = setTimeout(() => onTest(), 400);
    return () => clearTimeout(t);
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const field = "mt-1 w-full px-3 py-2 rounded-lg border border-gray-300 dark:border-gray-600 bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100 text-sm font-mono focus:outline-none focus:border-blue-500";
  return (
    <div className="space-y-3 mb-4">
      {!form.nvidia_key_set && (
        <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-3">
          <strong className="block text-sm text-gray-900 dark:text-gray-100 mb-2">Get a free NVIDIA API key</strong>
          <ol className="list-decimal pl-5 space-y-1.5 text-xs text-gray-700 dark:text-gray-300">
            <li>
              Sign in to your NVIDIA account at{' '}
              <button type="button" onClick={() => openLink('https://build.nvidia.com/')}
                      className="inline-flex items-center gap-1 font-medium text-blue-600 dark:text-blue-400 hover:underline focus:outline-none">
                build.nvidia.com <ExternalLink className="w-3 h-3" />
              </button>.
            </li>
            <li>Click your profile, then choose <strong>API Keys</strong> from the menu.</li>
            <li>Click <strong>Generate API Key</strong> in the API Keys panel.</li>
            <li>Give the key a name (optional) and choose when it expires (12 months by default).</li>
            <li>Click <strong>Generate Key</strong> and copy it somewhere safe. It's shown only once.</li>
            <li>Paste the key into the field below.</li>
            <li>Click <strong>Save and use online AI</strong>. It takes effect without a restart and is saved only on your computer.</li>
          </ol>
        </div>
      )}

      <label className="block text-sm text-gray-700 dark:text-gray-300">
        NVIDIA API key
        <input
          type="password"
          value={form.nvidia_api_key || ''}
          onChange={e => setForm(f => ({ ...f, nvidia_api_key: e.target.value.trim() }))}
          placeholder={form.nvidia_key_set ? `Saved key ${form.nvidia_key_hint}. Paste a new one to replace it.` : 'Paste your key: nvapi-…'}
          className={field}
          autoComplete="off"
          spellCheck={false}
        />
      </label>
      {typedKey && !looksRight && (
        <p className="text-xs text-amber-700 dark:text-amber-400">NVIDIA keys start with <code>nvapi-</code> and are about 70 characters long. Check that you copied all of it.</p>
      )}
      {busy && hasKey && <p className="text-xs text-gray-500">Checking the key with NVIDIA…</p>}
      {!busy && test && test.provider === 'nvidia' && test.ok && test.vision_ready === false && (
        <p className="text-xs rounded-lg p-2 text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-900/20">
          NVIDIA has no image model available for your key right now, so photos without text can't be analyzed online. Text documents work normally.
        </p>
      )}
      {!busy && test && test.provider === 'nvidia' && (
        test.ok
          ? <p className="text-xs rounded-lg p-2 text-green-700 dark:text-green-400 bg-green-50 dark:bg-green-900/20">
              {typedKey ? 'The key works. Click Save to use online AI.' : 'Connected to NVIDIA with your saved key.'}
            </p>
          : <p className="text-xs rounded-lg p-2 text-red-700 dark:text-red-400 bg-red-50 dark:bg-red-900/20">
              {test.code === 'bad_key' ? 'NVIDIA rejected this key. Copy it again from build.nvidia.com, or generate a new one.' : test.message}
            </p>
      )}

      <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-3 space-y-2">
        <p className="text-sm text-gray-700 dark:text-gray-300">
          DocuMind hides passwords, API keys and card numbers from NVIDIA.
          <span className="block text-xs text-gray-500 dark:text-gray-400 mt-0.5">Sensitive information never leaves this computer.</span>
        </p>
        {(
          <label className="block text-sm text-gray-700 dark:text-gray-300">
            In answers, show hidden values as
            <select className="mt-2 w-full px-4 py-3 rounded-xl border border-gray-300 dark:border-gray-600 bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100 text-sm focus:outline-none focus:border-blue-500"
                    value={form.secrets_in_answers || 'masked'}
                    onChange={e => setForm(f => ({ ...f, secrets_in_answers: e.target.value }))}>
              <option value="masked">Masked e.g card ****4242 (Recommended)</option>
              <option value="full">Unmasked (full values shown in chat)</option>
            </select>
          </label>
        )}
      </div>

      <details className="text-xs text-gray-500 dark:text-gray-400">
        <summary className="cursor-pointer">Online models DocuMind uses</summary>
        <ul className="mt-1 space-y-0.5 pl-1">
          <li>Answers: Nemotron 3 Ultra</li>
          <li>Search (embeddings): Nemotron 3.5 Embed 1B</li>
          <li>Image analysis: Nemotron 3.5 Super VL, or Gemma 3 12B (DocuMind uses whichever NVIDIA currently offers)</li>
        </ul>
      </details>
    </div>
  );
}

const CATEGORY_NAME = { llm: 'LLM', vision: 'Vision model', embedding: 'Embedding model' };
const SETTING_KEY = { llm: 'ollama_chat_model', vision: 'ollama_vision_model', embedding: 'ollama_embed_model' };

// One model picker: the dropdown, what's in memory, and Load / Unload.
// A model list that always opens below the box (a native list can open above it).
// Takes the same <option>/<optgroup> children as a <select>.
const textOf = (node) => React.Children.toArray(node).map(c => (typeof c === 'string' || typeof c === 'number') ? String(c) : (c && c.props ? textOf(c.props.children) : '')).join('');
function flattenOptions(children, group = null, out = []) {
  React.Children.toArray(children).forEach(c => {
    if (!c || !c.props) return;
    if (c.type === 'optgroup') { out.push({ header: c.props.label }); flattenOptions(c.props.children, c.props.label, out); }
    else if (c.type === 'option') out.push({ value: String(c.props.value), label: textOf(c.props.children), group, disabled: !!c.props.disabled });
    else if (c.type === React.Fragment) flattenOptions(c.props.children, group, out);
  });
  return out;
}

function ListBox({ value, onChange, children, className, label }) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const wrap = useRef(null);
  const list = useRef(null);
  const items = flattenOptions(children);
  const choices = items.filter(i => !i.header && !i.disabled);
  const current = items.find(i => !i.header && i.value === String(value));
  const id = useMemo(() => `lb-${Math.random().toString(36).slice(2, 8)}`, []);

  useEffect(() => {
    if (!open) return undefined;
    const away = (e) => { if (wrap.current && !wrap.current.contains(e.target)) setOpen(false); };
    document.addEventListener('mousedown', away);
    setActive(Math.max(0, choices.findIndex(c => c.value === String(value))));
    // the list opens below: bring it into view inside Settings if it reaches past the bottom
    requestAnimationFrame(() => list.current && list.current.scrollIntoView({ block: 'nearest' }));
    return () => document.removeEventListener('mousedown', away);
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!open || active < 0 || !list.current) return;
    const el = list.current.querySelector(`[data-i="${active}"]`);
    if (el) el.scrollIntoView({ block: 'nearest' });
  }, [active, open]);

  const pick = (v) => { setOpen(false); if (v !== String(value)) onChange(v); };
  const onKey = (e) => {
    if (e.key === 'Escape') { if (open) { e.stopPropagation(); setOpen(false); } return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) { setOpen(true); return; }
      setActive(a => Math.min(choices.length - 1, Math.max(0, a + (e.key === 'ArrowDown' ? 1 : -1))));
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (open && choices[active]) pick(choices[active].value); else setOpen(true);
    } else if (e.key === 'Tab') setOpen(false);
  };

  return (
    <div ref={wrap} className="relative">
      <button type="button" className={`${className} flex items-center justify-between gap-2 text-left`}
              aria-haspopup="listbox" aria-expanded={open} aria-controls={id} aria-label={label}
              onClick={() => setOpen(o => !o)} onKeyDown={onKey}>
        <span className="truncate">{current ? current.label : ''}</span>
        <ChevronDown className={`w-4 h-4 shrink-0 text-gray-400 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
      </button>
      {open && (
        <ul ref={list} id={id} role="listbox" aria-label={label}
            className="absolute left-0 right-0 top-full mt-1 z-50 max-h-72 overflow-auto rounded-xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 shadow-lg py-1 text-sm">
          {items.map((it, i) => it.header
            ? <li key={`h-${it.header}-${i}`} role="presentation" className="px-4 pt-2 pb-1 text-xs font-semibold text-gray-500 dark:text-gray-400">{it.header}</li>
            : (() => {
                const ci = choices.indexOf(it);
                const selected = it.value === String(value);
                return (
                  <li key={it.value} role="option" aria-selected={selected} aria-disabled={it.disabled || undefined} data-i={ci}
                      onMouseMove={() => ci >= 0 && ci !== active && setActive(ci)}
                      onMouseDown={e => e.preventDefault()}
                      onClick={() => !it.disabled && pick(it.value)}
                      className={`${it.group ? 'pl-7' : 'pl-4'} pr-4 py-2 cursor-pointer flex items-center justify-between gap-2 ${it.disabled ? 'opacity-50 cursor-not-allowed' : ''} ${ci === active ? 'bg-blue-50 dark:bg-blue-900/30' : ''} ${selected ? 'font-medium text-blue-700 dark:text-blue-300' : 'text-gray-800 dark:text-gray-100'}`}>
                    <span className="truncate">{it.label}</span>
                    {selected && <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />}
                  </li>
                );
              })())}
        </ul>
      )}
    </div>
  );
}

function ModelPicker({ title, hint, value, onChange, options, status, onLoad, onUnload, busy, extra, field, titleExtra }) {
  return (
    <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-sm font-medium text-gray-800 dark:text-gray-200">{title}{titleExtra}</span>
        {status}
      </div>
      <ListBox className={field} value={value} onChange={onChange} label={title}>
        {options}
      </ListBox>
      {extra}
      <div className="mt-2 flex items-center justify-between gap-3">
        <span className="text-xs text-gray-500 dark:text-gray-400">{hint}</span>
        {(onLoad || onUnload) && (
          <button type="button" disabled={busy} onClick={onUnload || onLoad}
                  className={`shrink-0 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${onUnload
                    ? 'border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-red-50 hover:text-red-700 hover:border-red-200 dark:hover:bg-red-900/20'
                    : 'border-blue-200 dark:border-blue-800 text-blue-700 dark:text-blue-300 hover:bg-blue-50 dark:hover:bg-blue-900/30'}`}>
            {busy ? (onUnload ? 'Unloading…' : 'Loading…') : (onUnload ? 'Unload' : 'Load')}
          </button>
        )}
      </div>
    </div>
  );
}

function MemoryStatus({ entry, sameAs }) {
  if (sameAs) return <span className="text-xs text-gray-500 dark:text-gray-400">Uses the LLM</span>;
  if (!entry) return null;
  if (entry.loaded) return <span className="inline-flex items-center gap-1.5 text-xs text-green-700 dark:text-green-400"><span className="w-2 h-2 rounded-full bg-green-500" />In memory, {formatBytes(entry.loaded.size)}</span>;
  if (entry.installed === false) return <span className="text-xs text-amber-700 dark:text-amber-400">Not downloaded</span>;
  return <span className="inline-flex items-center gap-1.5 text-xs text-gray-500 dark:text-gray-400"><span className="w-2 h-2 rounded-full bg-gray-300 dark:bg-gray-600" />Not in memory</span>;
}

// "Add your models": 1. choose a model you have in Ollama, 2. DocuMind detects what it is,
// 3. it's added to the right lists (LLM, Vision model, Embedding model).
const kindText = (cats) => cats.includes('embedding') ? 'an embedding model'
  : cats.includes('vision') ? 'an LLM that also reads images' : cats.includes('llm') ? 'an LLM' : 'a model of unknown type';
const capsText = (caps) => caps.includes('embedding') ? 'Embedding model' : caps.includes('vision') ? 'LLM, reads images' : caps.includes('completion') ? 'LLM' : '';

function AddModelsWizard({ others, running, onRefresh, onClose, onSetUp }) {
  const [step, setStep] = useState(1);
  const [picked, setPicked] = useState(others[0]?.id || '');
  const [detected, setDetected] = useState(null);      // {model, capabilities, categories}
  const [manual, setManual] = useState('llm');           // when Ollama can't say what a model is
  const [result, setResult] = useState(null);           // {model, added: [...]}
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [phase, setPhase] = useState('added');           // step 3: added | setting | ready | failed
  const [progress, setProgress] = useState(0);
  useEffect(() => { if (!picked && others[0]) setPicked(others[0].id); }, [others, picked]);

  // Set up model: make it DocuMind's model where it fits, save, then load it with a progress bar.
  // Ollama doesn't report load progress, so the bar eases toward 90% and completes when loading ends.
  const setUp = async () => {
    setPhase('setting'); setProgress(0); setProblem('');
    const started = Date.now();
    const timer = setInterval(() => {
      const t = (Date.now() - started) / 1000;
      setProgress(p => Math.max(p, Math.round(90 * (1 - Math.exp(-t / 8)))));
    }, 200);
    const { ok, message } = await onSetUp(result.model, result.added);
    clearInterval(timer);
    if (ok) { setProgress(100); setTimeout(() => setPhase('ready'), 400); }
    else { setProblem(message); setPhase('failed'); }
  };
  const post = (path, body) => apiJson(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .catch(() => ({ ok: false, data: { detail: "Couldn't reach Ollama. Is it running?" } }));

  const check = async () => {
    setBusy(true); setProblem('');
    const { ok, data } = await post('/ollama/models/detect', { model: picked });
    setBusy(false);
    if (!ok) { setProblem(data.detail || "Couldn't check this model."); return; }
    setDetected(data); setStep(2);
  };
  const add = async () => {
    setBusy(true); setProblem('');
    let res;
    if (detected.categories.length) {
      res = await post('/ollama/models/auto', { model: detected.model });
      if (res.ok) res.data = { model: detected.model, added: detected.categories };
    } else {
      res = await post('/ollama/models', { model: detected.model, category: manual });
      if (res.ok) res.data = { model: detected.model, added: [manual] };
      else if (res.data?.detail?.includes('already')) res = { ok: true, data: { model: detected.model, added: [manual] } };
    }
    setBusy(false);
    if (!res.ok) { setProblem(res.data.detail || "Couldn't add the model."); return; }
    setResult(res.data); setStep(3); onRefresh();
  };
  const again = () => { setStep(1); setDetected(null); setResult(null); setPicked(''); setProblem(''); setPhase('added'); onRefresh(); };
  const steps = ['Choose a model', 'Check it', 'Set up'];
  const primary = "px-4 py-2 text-sm font-medium rounded-xl bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2";
  const secondary = "px-4 py-2 text-sm font-medium rounded-xl border border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-gray-50 dark:hover:bg-gray-700 focus:outline-none";

  return (
    <div className="fixed inset-0 z-[110] flex items-center justify-center p-4 bg-black/40" role="dialog" aria-modal="true" aria-labelledby="add-models-title">
      <div className="w-full max-w-md rounded-2xl bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 shadow-2xl p-6">
        <div className="flex items-center justify-between gap-3">
          <h3 id="add-models-title" className="text-lg font-semibold text-gray-900 dark:text-white">Add your models</h3>
          <button type="button" onClick={onClose} aria-label="Close" className="p-1 rounded-lg text-gray-500 hover:bg-gray-100 dark:hover:bg-gray-700 focus:outline-none"><X className="w-5 h-5" /></button>
        </div>
        <ol className="mt-4 mb-5 flex items-center gap-2 text-xs" aria-label="Steps">
          {steps.map((label, i) => (
            <li key={label} className="flex items-center gap-2 min-w-0" aria-current={step === i + 1 ? 'step' : undefined}>
              <span className={`w-5 h-5 shrink-0 rounded-full flex items-center justify-center font-semibold ${step > i + 1 ? 'bg-green-500 text-white' : step === i + 1 ? 'bg-blue-600 text-white' : 'bg-gray-100 dark:bg-gray-700 text-gray-500'}`}>
                {step > i + 1 ? '✓' : i + 1}
              </span>
              <span className={`truncate ${step === i + 1 ? 'font-medium text-gray-900 dark:text-gray-100' : 'text-gray-500 dark:text-gray-400'}`}>{label}</span>
              {i < steps.length - 1 && <span className="w-4 h-px bg-gray-300 dark:bg-gray-600 shrink-0" />}
            </li>
          ))}
        </ol>

        {step === 1 && (
          !running ? (
            <p className="text-sm text-gray-600 dark:text-gray-300">Start Ollama first. Your models are the ones you've downloaded with Ollama.</p>
          ) : others.length === 0 ? (
            <div className="text-sm text-gray-600 dark:text-gray-300">
              <p>You don't have other models in Ollama yet. Download one in Terminal, for example:</p>
              <CopyCommand text="ollama pull mistral" />
              <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">Find more models at ollama.com/search. When the download finishes, click Check again.</p>
              <div className="mt-5 flex justify-end gap-2">
                <button type="button" className={secondary} onClick={onClose}>Close</button>
                <button type="button" className={primary} onClick={onRefresh}>Check again</button>
              </div>
            </div>
          ) : (
            <>
              <p className="text-sm text-gray-600 dark:text-gray-300 mb-3">Choose a model you've already downloaded with Ollama.</p>
              <div className="max-h-64 overflow-y-auto space-y-2" role="radiogroup" aria-label="Models in Ollama">
                {others.map(o => (
                  <label key={o.id} className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-3 cursor-pointer text-sm ${picked === o.id ? 'border-blue-500 bg-blue-50 dark:bg-blue-900/20' : 'border-gray-200 dark:border-gray-700 hover:border-gray-300'}`}>
                    <span className="flex items-center gap-3 min-w-0">
                      <input type="radio" name="add-model" checked={picked === o.id} onChange={() => setPicked(o.id)} />
                      <span className="truncate text-gray-900 dark:text-gray-100">{o.id}</span>
                    </span>
                    {capsText(o.capabilities || []) && <span className="shrink-0 text-xs text-gray-500 dark:text-gray-400">{capsText(o.capabilities)}</span>}
                  </label>
                ))}
              </div>
              {problem && <p className="mt-3 text-xs text-red-700 dark:text-red-400" role="alert">{problem}</p>}
              <div className="mt-5 flex justify-end gap-2">
                <button type="button" className={secondary} onClick={onClose}>Cancel</button>
                <button type="button" className={primary} disabled={!picked || busy} onClick={check}>{busy ? 'Checking…' : 'Next'}</button>
              </div>
            </>
          )
        )}

        {step === 2 && detected && (
          <>
            {detected.categories.length ? (
              <div className="text-sm text-gray-700 dark:text-gray-300">
                <p><strong className="text-gray-900 dark:text-gray-100">{detected.model}</strong> is {kindText(detected.categories)}.</p>
                <p className="mt-2">DocuMind will add it to: <strong>{detected.categories.map(c => CATEGORY_NAME[c]).join(' and ')}</strong>.</p>
              </div>
            ) : (
              <div className="text-sm text-gray-700 dark:text-gray-300">
                <p>Ollama didn't say what <strong>{detected.model}</strong> does. Choose where it fits:</p>
                <select className="mt-2 w-full px-4 py-3 rounded-xl border border-gray-300 dark:border-gray-600 bg-white dark:bg-gray-900 text-sm" value={manual} onChange={e => setManual(e.target.value)} aria-label="Use it as">
                  {['llm', 'vision', 'embedding'].map(c => <option key={c} value={c}>{CATEGORY_NAME[c]}</option>)}
                </select>
              </div>
            )}
            {problem && <p className="mt-3 text-xs text-red-700 dark:text-red-400" role="alert">{problem}</p>}
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" className={secondary} onClick={() => { setStep(1); setProblem(''); }}>Back</button>
              <button type="button" className={primary} disabled={busy} onClick={add}>{busy ? 'Adding…' : 'Add model'}</button>
            </div>
          </>
        )}

        {step === 3 && result && (
          <>
            {phase === 'added' && (
              <>
                <p className="text-sm text-gray-700 dark:text-gray-300">
                  <CheckCircle2 className="inline w-4 h-4 mr-1 -mt-0.5 text-green-600" aria-hidden="true" />
                  Added <strong className="text-gray-900 dark:text-gray-100">{result.model}</strong> to {result.added.map(c => CATEGORY_NAME[c]).join(' and ')}.
                </p>
                <p className="mt-2 text-sm text-gray-600 dark:text-gray-300">Set it up to start using it now: DocuMind loads the model into memory.</p>
                <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">Models can be selected and loaded anytime from the lists.</p>
                <div className="mt-5 flex flex-wrap justify-end gap-2">
                  <button type="button" className={secondary} onClick={again}>Add another</button>
                  <button type="button" className={secondary} onClick={onClose}>Later</button>
                  <button type="button" className={primary} onClick={setUp}>Set up model</button>
                </div>
              </>
            )}
            {phase === 'setting' && (
              <div aria-live="polite">
                <p className="text-sm text-gray-700 dark:text-gray-300">Loading <strong className="text-gray-900 dark:text-gray-100">{result.model}</strong> into memory…</p>
                <div className="mt-3 h-2 rounded-full bg-gray-100 dark:bg-gray-700 overflow-hidden" role="progressbar"
                     aria-label={`Loading ${result.model}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}>
                  <div className="h-full rounded-full bg-blue-600 transition-[width] duration-300" style={{ width: `${progress}%` }} />
                </div>
                <p className="mt-1.5 text-xs text-gray-500 dark:text-gray-400 tabular-nums">{progress}%</p>
              </div>
            )}
            {phase === 'ready' && (
              <>
                <div className="flex items-start gap-3 rounded-xl bg-green-50 dark:bg-green-900/20 p-4">
                  <CheckCircle2 className="w-5 h-5 mt-0.5 shrink-0 text-green-600 dark:text-green-400" aria-hidden="true" />
                  <div>
                    <p className="text-base font-medium text-green-800 dark:text-green-300">{result.model} is ready to use.</p>
                    {result.added.includes('embedding') && (
                      <p className="mt-1 text-sm text-green-800/80 dark:text-green-300/80">Your documents are re-indexed with it on your next question.</p>
                    )}
                  </div>
                </div>
                <div className="mt-5 flex justify-end gap-2">
                  <button type="button" className={secondary} onClick={again}>Add another</button>
                  <button type="button" className={primary} onClick={onClose}>Done</button>
                </div>
              </>
            )}
            {phase === 'failed' && (
              <>
                <p className="text-sm text-red-700 dark:text-red-400" role="alert">{problem}</p>
                <div className="mt-5 flex justify-end gap-2">
                  <button type="button" className={secondary} onClick={onClose}>Done</button>
                  <button type="button" className={primary} onClick={setUp}>Try again</button>
                </div>
              </>
            )}
          </>
        )}
      </div>
    </div>
  );
}

// One line in the bottom part of Settings: label and short note on the left, actions on the right.
const ROW_BTN = 'inline-flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-gray-700 dark:text-gray-200 rounded-lg border border-gray-200 dark:border-gray-600 hover:bg-gray-50 dark:hover:bg-gray-700 disabled:opacity-60 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 whitespace-nowrap';
const ROW_BTN_DANGER = 'inline-flex items-center px-3 py-1.5 text-sm font-medium text-red-600 dark:text-red-400 rounded-lg border border-red-200 dark:border-red-800 hover:bg-red-50 dark:hover:bg-red-900/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500 whitespace-nowrap';
function SettingsRow({ title, text, children }) {
  return (
    <div className="flex items-center justify-between gap-4 px-4 py-3">
      <div className="min-w-0">
        <p className="text-sm font-medium text-gray-900 dark:text-gray-100">{title}</p>
        {text && <p className="text-xs text-gray-500 dark:text-gray-400 mt-0.5">{text}</p>}
      </div>
      <div className="flex items-center gap-2 shrink-0">{children}</div>
    </div>
  );
}

// Settings > Uninstall DocuMind. Only models DocuMind itself downloaded (that weren't on the computer
// before) are listed, so models the user already had are never removed.
function UninstallFlow({ onClose }) {
  const [phase, setPhase] = useState('loading');      // loading | choose | confirm | working | done | failed
  const [info, setInfo] = useState(null);              // {running, installed, models: [{id, category, size, label}]}
  const [keep, setKeep] = useState(new Set());         // models NOT to remove (everything is selected at first)
  const [result, setResult] = useState(null);          // {removed, problems, outcome}
  const [problem, setProblem] = useState('');
  const [startingOllama, setStartingOllama] = useState(false);

  const load = async () => {
    const { ok, data } = await apiJson('/uninstall/models').catch(() => ({ ok: false, data: {} }));
    if (!ok) { setProblem(data.detail || "Couldn't check DocuMind's models."); setPhase('failed'); return; }
    setInfo(data); setKeep(new Set()); setPhase('choose');
  };
  useEffect(() => { load(); }, []);

  const models = info?.models || [];
  const selected = models.filter(m => !keep.has(m.id));
  const toggle = (id) => setKeep(prev => { const n = new Set(prev); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const startOllama = async () => {
    setStartingOllama(true);
    await apiJson('/ollama/start', { method: 'POST' }).catch(() => null);
    setStartingOllama(false); load();
  };
  const run = async () => {
    setPhase('working'); setProblem('');
    const { ok, data } = await apiJson('/uninstall', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ remove_models: selected.map(m => m.id) }) }).catch(() => ({ ok: false, data: {} }));
    if (!ok) { setProblem(data.detail || "DocuMind couldn't be uninstalled."); setPhase('failed'); return; }
    let outcome = 'removed';
    try {
      const { invoke } = await import('@tauri-apps/api/core');
      outcome = await invoke('uninstall_app');
    } catch (err) {
      setProblem(`Your models and data were removed, but DocuMind couldn't remove itself: ${err}`); setPhase('failed'); return;
    }
    setResult({ ...data, outcome }); setPhase('done');
  };
  const quit = async () => { try { const { invoke } = await import('@tauri-apps/api/core'); await invoke('quit_app'); } catch { /* not in the app */ } };

  const groups = [['llm', 'LLM'], ['vision', 'Vision model'], ['embedding', 'Embedding model']]
    .map(([cat, name]) => [name, models.filter(m => m.category === cat)]).filter(([, list]) => list.length);
  const totalGB = selected.reduce((sum, m) => sum + (m.size || 0), 0);
  const primary = "px-4 py-2 text-sm font-medium rounded-xl bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2";
  const danger = "px-4 py-2 text-sm font-medium rounded-xl bg-red-600 text-white hover:bg-red-700 disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500 focus-visible:ring-offset-2";
  const secondary = "px-4 py-2 text-sm font-medium rounded-xl border border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-gray-50 dark:hover:bg-gray-700 focus:outline-none";
  const box = "w-full rounded-2xl bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 shadow-2xl p-6";

  return (
    <div className="fixed inset-0 z-[110] flex items-center justify-center p-4 bg-black/40">
      {(phase === 'loading' || phase === 'choose') && (
        <div className={`${box} max-w-md`} role="dialog" aria-modal="true" aria-labelledby="uninstall-title" aria-describedby="uninstall-subtitle">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3 id="uninstall-title" className="text-lg font-semibold text-gray-900 dark:text-white">Uninstallation</h3>
              <p id="uninstall-subtitle" className="mt-1 text-sm text-gray-500 dark:text-gray-400">Selected models will be uninstalled</p>
            </div>
            <button type="button" onClick={onClose} aria-label="Close" className="p-1 rounded-lg text-gray-500 hover:bg-gray-100 dark:hover:bg-gray-700 focus:outline-none"><X className="w-5 h-5" /></button>
          </div>
          {phase === 'loading' ? <p className="mt-5 text-sm text-gray-500">Checking DocuMind's models…</p> : (
            <>
              <div className="mt-5 max-h-72 overflow-y-auto space-y-4">
                {!info.running ? (
                  <div className="text-sm text-gray-600 dark:text-gray-300">
                    <p>Ollama isn't running, so DocuMind can't check which of its models are still on this computer.</p>
                    {info.installed && <button type="button" className={`${secondary} mt-3`} disabled={startingOllama} onClick={startOllama}>{startingOllama ? 'Starting Ollama…' : 'Start Ollama'}</button>}
                    <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">You can also uninstall without removing any models.</p>
                  </div>
                ) : models.length === 0 ? (
                  <p className="text-sm text-gray-600 dark:text-gray-300">DocuMind hasn't downloaded any models, so there are none to uninstall.</p>
                ) : groups.map(([name, list]) => (
                  <fieldset key={name}>
                    <legend className="text-xs font-medium text-gray-500 dark:text-gray-400 mb-2">{name}</legend>
                    <div className="space-y-2">
                      {list.map(m => (
                        <label key={m.id} className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-3 cursor-pointer text-sm ${keep.has(m.id) ? 'border-gray-200 dark:border-gray-700' : 'border-red-200 dark:border-red-900 bg-red-50/60 dark:bg-red-900/10'}`}>
                          <span className="flex items-center gap-3 min-w-0">
                            <input type="checkbox" checked={!keep.has(m.id)} onChange={() => toggle(m.id)} />
                            <span className="truncate text-gray-900 dark:text-gray-100">{m.label !== m.id ? `${m.label} ` : ''}<span className="text-gray-500 dark:text-gray-400">{m.id}</span></span>
                          </span>
                          <span className="shrink-0 text-xs text-gray-500 dark:text-gray-400 tabular-nums">{formatBytes(m.size)}</span>
                        </label>
                      ))}
                    </div>
                  </fieldset>
                ))}
              </div>
              {info.running && <p className="mt-4 text-xs text-gray-500 dark:text-gray-400">Only models DocuMind downloaded are listed. Models you had before DocuMind stay on your computer.</p>}
              <div className="mt-5 flex justify-end gap-2">
                <button type="button" className={secondary} onClick={() => { setKeep(new Set(models.map(m => m.id))); setPhase('confirm'); }}>Keep all</button>
                <button type="button" className={danger} onClick={() => setPhase('confirm')}>Uninstall</button>
              </div>
            </>
          )}
        </div>
      )}

      {phase === 'confirm' && (
        <div className={`${box} max-w-sm`} role="alertdialog" aria-modal="true" aria-labelledby="uninstall-confirm-title" aria-describedby="uninstall-confirm-text">
          <h3 id="uninstall-confirm-title" className="text-lg font-semibold text-gray-900 dark:text-white">Are you sure you want to uninstall DocuMind?</h3>
          <div id="uninstall-confirm-text" className="mt-3 space-y-1.5 text-sm text-gray-600 dark:text-gray-300">
            <p>{selected.length ? `${selected.length} model${selected.length === 1 ? '' : 's'} will be uninstalled (${formatBytes(totalGB)}).` : 'All models are kept.'}</p>
            <p>Your documents, chats and settings in DocuMind will be deleted.</p>
          </div>
          <div className="mt-6 flex justify-end gap-2">
            <button type="button" className={secondary} onClick={onClose} autoFocus>Cancel</button>
            <button type="button" className={danger} onClick={run}>Yes, uninstall</button>
          </div>
        </div>
      )}

      {phase === 'working' && (
        <div className={`${box} max-w-sm`} role="dialog" aria-modal="true" aria-live="polite">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white">Uninstalling DocuMind…</h3>
          <p className="mt-3 text-sm text-gray-600 dark:text-gray-300">{selected.length ? 'Removing models, then your data and the app.' : 'Removing your data and the app.'}</p>
          <div className="mt-4 h-2 rounded-full bg-gray-100 dark:bg-gray-700 overflow-hidden"><div className="h-full w-1/3 rounded-full bg-blue-600 animate-pulse" /></div>
        </div>
      )}

      {phase === 'done' && result && (
        <div className={`${box} max-w-sm`} role="dialog" aria-modal="true" aria-live="polite">
          {result.outcome === 'removed' ? (
            <>
              <h3 className="text-lg font-semibold text-gray-900 dark:text-white">DocuMind has been uninstalled.</h3>
              <p className="mt-3 text-sm text-gray-600 dark:text-gray-300">It closes in a moment. Thank you for using DocuMind.</p>
            </>
          ) : (
            <>
              <h3 className="text-lg font-semibold text-gray-900 dark:text-white">One last step</h3>
              <p className="mt-3 text-sm text-gray-600 dark:text-gray-300">Your models and data are removed. To remove the app itself:</p>
              {result.outcome.startsWith('manual:sudo') ? <CopyCommand text={result.outcome.slice(7)} /> : <p className="mt-2 text-sm text-gray-700 dark:text-gray-200">{result.outcome.slice(7)}</p>}
              <div className="mt-6 flex justify-end"><button type="button" className={primary} onClick={quit}>Close DocuMind</button></div>
            </>
          )}
          {result.problems?.length > 0 && <p className="mt-3 text-xs text-amber-700 dark:text-amber-400">{result.problems.join(' ')}</p>}
        </div>
      )}

      {phase === 'failed' && (
        <div className={`${box} max-w-sm`} role="alertdialog" aria-modal="true">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white">DocuMind wasn't uninstalled</h3>
          <p className="mt-3 text-sm text-red-700 dark:text-red-400">{problem}</p>
          <div className="mt-6 flex justify-end"><button type="button" className={secondary} onClick={onClose}>Close</button></div>
        </div>
      )}
    </div>
  );
}

// Shown when the models to load need more memory than the GPU (or, without one, the computer) has.
function NotEnoughMemoryModal({ info, onClose }) {
  const ref = useRef(null);
  useEffect(() => {
    ref.current?.focus();
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); onClose(); } };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, []);
  const where = info.kind === 'cpu' ? 'free memory' : 'memory the GPU can use';
  return createPortal(
    <div className="fixed inset-0 z-[300] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4 modal-fade" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div role="alertdialog" aria-modal="true" aria-labelledby="nem-title" aria-describedby="nem-text"
           className="bg-white dark:bg-gray-800 rounded-2xl p-6 max-w-sm w-full shadow-2xl border border-gray-200 dark:border-gray-700 modal-pop">
        <div className="flex items-center gap-3 mb-4 text-amber-600 dark:text-amber-400">
          <AlertTriangle className="w-6 h-6 shrink-0" />
          <h3 id="nem-title" className="text-lg font-semibold">Not enough memory</h3>
        </div>
        <p id="nem-text" className="text-sm text-gray-600 dark:text-gray-300">
          Choose different models or models with less parameters and try loading again.
        </p>
        {info.need && info.available && (
          <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">
            {info.model ? <><span className="font-medium text-gray-700 dark:text-gray-200">{info.model}</span> with the models already loaded needs </> : 'These models need '}
            about {info.need}; this computer has {info.available} of {where}.
          </p>
        )}
        <div className="flex justify-end mt-6">
          <button ref={ref} onClick={onClose}
                  className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400">
            OK
          </button>
        </div>
      </div>
    </div>,
    document.body
  );
}
const isMemoryError = (detail) => detail && typeof detail === 'object' && detail.code === 'not_enough_memory';

function OllamaSettings({ form, setForm, onSaved }) {
  const [catalog, setCatalog] = useState(null);          // {running, models, other_installed, loaded}
  const [busyModel, setBusyModel] = useState('');
  const [problem, setProblem] = useState('');
  const [noMemory, setNoMemory] = useState(null);
  const [wizard, setWizard] = useState(false);
  // what's saved: shown as "(default)" in the lists; DocuMind's own pick is "(recommended)"
  const [saved, setSaved] = useState(() => ({ ollama_chat_model: form.ollama_chat_model, ollama_vision_model: form.ollama_vision_model,
    ollama_embed_model: form.ollama_embed_model, ollama_context: form.ollama_context, ollama_vision_context: form.ollama_vision_context,
    thinking: form.thinking, think_budget: form.think_budget }));
  const [llmFilter, setLlmFilter] = useState('all');
  const set = (key, value) => setForm(f => ({ ...f, [key]: value }));
  const rec = form.recommended || {};
  const ram = form.ram_gb || 0;
  const defaults = form.defaults || {};

  const refresh = async () => {
    const { ok, data } = await apiJson('/ollama/models').catch(() => ({ ok: false }));
    if (ok) { setModelCatalog(data.models); setCatalog(data); }
  };
  useEffect(() => {
    let stop = false, timer = null;
    const tick = async () => { await refresh(); if (!stop) timer = setTimeout(tick, 4000); };
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, []);

  const models = catalog?.models || [];
  const inCategory = (cat) => models.filter(m => m.category === cat);
  // "model" and "model:latest" are the same model in Ollama
  const sameName = (id) => String(id || '').toLowerCase().replace(/:latest$/, '');
  const listedIn = (cat, id) => inCategory(cat).some(m => sameName(m.id) === sameName(id));
  // A saved choice that's no longer in a list (e.g. a model DocuMind no longer offers) falls back to
  // the recommended one, so it never shows up as a stray entry.
  useEffect(() => {
    if (!models.length) return;
    const f = form;
    const d = f.defaults || {};
    const next = {};
    if (f.ollama_chat_model && !listedIn('llm', f.ollama_chat_model)) next.ollama_chat_model = d.ollama_chat_model || 'qwen3.5:4b';
    const chat = next.ollama_chat_model || f.ollama_chat_model;
    const v = f.ollama_vision_model;
    if (v && v !== 'same' && v !== 'off' && !listedIn('vision', v)) next.ollama_vision_model = d.ollama_vision_model || 'same';
    if ((next.ollama_vision_model || v) === 'same' && !seesImages(chat)) next.ollama_vision_model = 'qwen3-vl:4b-thinking';
    if (f.ollama_embed_model && !listedIn('embedding', f.ollama_embed_model)) next.ollama_embed_model = d.ollama_embed_model || 'embeddinggemma:300m';
    if (Object.keys(next).length) { setForm(prev => ({ ...prev, ...next })); saveNow(next); }
  }, [models]); // eslint-disable-line react-hooks/exhaustive-deps
  const entryFor = (id, cat) => models.find(m => m.id === id && m.category === cat) || models.find(m => m.id === id);
  const chatSees = seesImages(form.ollama_chat_model);
  const visionValue = form.ollama_vision_model || 'off';
  const visionModel = visionValue === 'same' ? null : (visionValue === 'off' ? null : visionValue);

  const need = estimateMemoryGB(form.ollama_chat_model, form.ollama_context);
  const tooHeavy = ram > 0 && need !== null && need > ram - 3.5;
  const chatLabel = (catalogFind(form.ollama_chat_model)?.label) || form.ollama_chat_model;
  const visionNeed = visionModel ? estimateMemoryGB(visionModel, visionContext(form)) : null;
  const visionTooHeavy = ram > 0 && visionNeed !== null && visionNeed > ram - 3.5;
  const ctx = CONTEXT_OPTIONS.find(c => c.id === form.ollama_context);
  const recCtx = CONTEXT_OPTIONS.find(c => c.id === rec.ollama_context);
  const field = "mt-2 w-full px-4 py-3 rounded-xl border border-gray-300 dark:border-gray-600 bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100 text-sm focus:outline-none focus:border-blue-500";
  const tag = (id, key) => (id === defaults[key] ? ' (recommended)' : '');
  const optionText = (m, key) => `${m.label}${tag(m.id, key)}`;
  const noteOf = (id) => { const n = catalogFind(id)?.note; return n && n !== 'added by you' ? ` (${n})` : ''; };
  const needs16 = (id) => { const need = catalogFind(id)?.min_ram_gb || 0; return need >= 16 ? ` Best with ${need} GB of memory or more.` : ''; };
  // Settings that need no loading save themselves (only the context window waits for Save).
  const saveNow = async (changes) => {
    const { ok, data } = await apiJson('/settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(changes) })
      .catch(() => ({ ok: false, data: {} }));
    if (ok) { setSaved(prev => ({ ...prev, ...changes })); if (onSaved) onSaved(data); }
    else setProblem(data.detail || "Couldn't save the setting.");
  };
  const options = (cat, key, current, show = 'all') => {
    const kind = (m) => (seesImages(m.id) ? 'image' : 'text');
    const list = inCategory(cat)
      .filter(m => show === 'all' || kind(m) === show || m.id === current)
      .slice().sort((x, y) => cat === 'llm' ? ((x.download_gb || 0) - (y.download_gb || 0) || x.label.localeCompare(y.label)) : 0);
    const seen = new Set();
    const once = (m) => { const k = sameName(m.id); if (seen.has(k)) return false; seen.add(k); return true; };
    const listed = list.filter(m => m.source !== 'user_added').filter(once);
    const added = list.filter(m => m.source === 'user_added').filter(once);
    return (
      <>
        {listed.map(m => <option key={m.id} value={m.id}>{optionText(m, key)}</option>)}
        {added.length > 0 && <optgroup label="Added by you">{added.map(m => <option key={m.id} value={m.id}>{m.id}{tag(m.id, key)}</option>)}</optgroup>}
      </>
    );
  };

  const chooseLLM = (id) => setForm(f => ({ ...f, ollama_chat_model: id,
    ollama_vision_model: seesImages(id)
      ? (f.ollama_vision_model === 'off' ? 'off' : 'same')
      : (f.ollama_vision_model === 'same' ? 'qwen3-vl:4b-thinking' : f.ollama_vision_model) }));

  const act = async (path, model, category) => {
    setBusyModel(model); setProblem('');
    const { ok, data } = await apiJson(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, category, context: Number(category === 'vision' ? visionContext(form) : form.ollama_context) }) })
      .catch(() => ({ ok: false, data: {} }));
    if (!ok && isMemoryError(data.detail)) setNoMemory(data.detail);
    else if (!ok) setProblem(data.detail || "Couldn't reach Ollama. Is it running?");
    await refresh();
    setBusyModel('');
  };
  const loadButtons = (id, category) => {
    const e = entryFor(id, category);
    if (!catalog?.running || !e || e.installed === false) return {};
    return e.loaded ? { onUnload: () => act('/ollama/unload', id, category) } : { onLoad: () => act('/ollama/load', id, category) };
  };

  const removeModel = async (m) => {
    setProblem('');
    const { ok, data } = await apiJson(`/ollama/models?model=${encodeURIComponent(m.id)}&category=${m.category}`, { method: 'DELETE' });
    if (!ok) { setProblem(data.detail || "Couldn't remove the model."); return; }
    const key = SETTING_KEY[m.category];
    if (form[key] === m.id) set(key, defaults[key] || '');
    await refresh();
  };
  const others = catalog?.other_installed || [];
  // Add your models > Set up model: make it the model for every list it was added to, save, load it.
  const setUpModel = async (id, added) => {
    const changes = { provider: 'ollama' };
    const names = [];
    if (added.includes('llm')) {
      changes.ollama_chat_model = id; names.push('LLM');
      if (added.includes('vision')) { changes.ollama_vision_model = 'same'; names.push('vision model'); }
      else if (form.ollama_vision_model === 'same') changes.ollama_vision_model = 'qwen3-vl:4b-thinking';
    } else if (added.includes('vision')) { changes.ollama_vision_model = id; names.push('vision model'); }
    if (added.includes('embedding')) { changes.ollama_embed_model = id; names.push('embedding model'); }
    const roleText = names.join(' and ');
    const put = await apiJson('/settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(changes) })
      .catch(() => ({ ok: false, data: {} }));
    if (!put.ok) return { ok: false, message: put.data.detail || "Couldn't save the settings.", roleText };
    setForm(f => ({ ...f, ...changes }));
    setSaved(prev => ({ ...prev, ...changes }));
    if (onSaved) onSaved(put.data);
    const category = added.includes('embedding') ? 'embedding' : (added.includes('llm') ? 'llm' : 'vision');
    const load = await apiJson('/ollama/load', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: id, category, context: Number(category === 'vision' ? visionContext(form) : form.ollama_context) }) })
      .catch(() => ({ ok: false, data: {} }));
    await refresh();
    if (!load.ok && isMemoryError(load.data.detail)) {
      setNoMemory(load.data.detail);
      return { ok: false, message: `It's saved as your ${roleText}, but there isn't enough memory to load it.`, roleText };
    }
    if (!load.ok) return { ok: false, message: `It's saved as your ${roleText}, but it couldn't be loaded: ${load.data.detail || "Ollama didn't answer."}`, roleText };
    return { ok: true, roleText };
  };
  // under a dropdown showing a model the user added: take it off DocuMind's list
  const removeLink = (id, category) => {
    const e = models.find(m => m.id === id && m.category === category && m.source === 'user_added');
    if (!e) return null;
    return (
      <button type="button" onClick={() => removeModel(e)} title="Takes it off this list. The model stays in Ollama."
              className="mt-2 inline-flex items-center gap-1 text-xs text-gray-500 hover:text-red-700 dark:hover:text-red-400 focus:outline-none">
        <Trash2 className="w-3.5 h-3.5" /> Remove {id} from this list
      </button>
    );
  };
  const inMemory = catalog?.loaded || [];
  const small = "px-3 py-1.5 text-xs font-medium rounded-lg border border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-gray-50 dark:hover:bg-gray-700 focus:outline-none disabled:opacity-50";

  return (
    <div className="space-y-5 mb-4">
      {noMemory && <NotEnoughMemoryModal info={noMemory} onClose={() => setNoMemory(null)} />}
      <div className="grid gap-4 sm:grid-cols-2 items-start">
        {/* Left: the models */}
        <div className="space-y-4">
          <ModelPicker title="LLM" field={field}
            titleExtra={<LlmFilter value={llmFilter} onChange={setLlmFilter} />}
            hint={`Answers your questions${chatSees ? ' and reads photos' : ', text only'}.${needs16(form.ollama_chat_model)}`}
            value={form.ollama_chat_model} onChange={chooseLLM}
            options={options('llm', 'ollama_chat_model', form.ollama_chat_model, llmFilter)}
            status={<MemoryStatus entry={entryFor(form.ollama_chat_model, 'llm')} />}
            extra={removeLink(form.ollama_chat_model, 'llm')}
            busy={busyModel === form.ollama_chat_model} {...loadButtons(form.ollama_chat_model, 'llm')} />

          <ModelPicker title="Vision model" field={field}
            hint={`Reads photos without text and chart screenshots${visionModel ? noteOf(visionModel) : ''}.${visionModel ? needs16(visionModel) : ''}`}
            value={visionValue} onChange={v => { set('ollama_vision_model', v); if (v === 'same' || v === 'off') saveNow({ ollama_vision_model: v }); }}
            options={<>
              {chatSees && <option value="same">Same as LLM{tag('same', 'ollama_vision_model')}</option>}
              {options('vision', 'ollama_vision_model', visionValue)}
              <option value="off">Off (only read text in images)</option>
            </>}
            status={<MemoryStatus entry={visionModel ? entryFor(visionModel, 'vision') : null} sameAs={visionValue === 'same'} />}
            extra={visionModel ? removeLink(visionModel, 'vision') : null}
            busy={busyModel === visionModel} {...(visionModel ? loadButtons(visionModel, 'vision') : {})} />

          <ModelPicker title="Embedding model" field={field}
            hint={`Finds the right passages${noteOf(form.ollama_embed_model)}. Changing it re-indexes your documents on your next question.`}
            value={form.ollama_embed_model || 'embeddinggemma:300m'} onChange={v => set('ollama_embed_model', v)}
            options={options('embedding', 'ollama_embed_model', form.ollama_embed_model)}
            status={<MemoryStatus entry={entryFor(form.ollama_embed_model, 'embedding')} />}
            extra={removeLink(form.ollama_embed_model, 'embedding')}
            busy={busyModel === form.ollama_embed_model} {...loadButtons(form.ollama_embed_model, 'embedding')} />
        </div>

        {/* Right: windows and thinking (these need Save) */}
        <div className="space-y-4">
          <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-4">
            <span className="text-sm font-medium text-gray-800 dark:text-gray-200">LLM context window</span>
            <ListBox className={field} value={String(form.ollama_context)} onChange={v => set('ollama_context', v)} label="LLM context window">
              {CONTEXT_OPTIONS.map(c => <option key={c.id} value={c.id}>{c.label}{tag(c.id, 'ollama_context')}</option>)}
            </ListBox>
            <span className="block mt-2 text-xs text-gray-500 dark:text-gray-400">
              How much of your documents the LLM reads for each answer.
              {Number(form.ollama_context) >= 65536 && ' Bigger windows take longer to start answering when they are full.'}
              {(() => {
                const top = catalogFind(form.ollama_chat_model)?.max_context;
                return top && top < Number(form.ollama_context)
                  ? ` ${catalogFind(form.ollama_chat_model).label} supports up to ${Math.round(top / 1024)}K, so DocuMind uses ${Math.round(top / 1024)}K.` : '';
              })()}
              {String(form.ollama_context) !== String(saved.ollama_context) && <span className="block mt-1 font-medium text-blue-600 dark:text-blue-400">Save to apply this change.</span>}
            </span>
          </div>

          <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-4">
            <span className="text-sm font-medium text-gray-800 dark:text-gray-200">Vision model context window</span>
            <ListBox className={field} value={String(form.ollama_vision_context || '8192')} onChange={v => set('ollama_vision_context', v)} label="Vision model context window">
              {VISION_CONTEXT_OPTIONS.map(c => <option key={c.id} value={c.id}>{c.label}{c.id === '8192' ? ' (default)' : ''}</option>)}
            </ListBox>
            <span className="block mt-2 text-xs text-gray-500 dark:text-gray-400">
              {visionValue === 'same'
                ? 'The LLM reads the images, so it uses the LLM context window instead.'
                : visionValue === 'off' ? 'Image analysis is off.' : 'How much the vision model can hold: the picture, the question and its reasoning.'}
              {String(form.ollama_vision_context || '8192') !== String(saved.ollama_vision_context || '8192') && <span className="block mt-1 font-medium text-blue-600 dark:text-blue-400">Save to apply this change.</span>}
            </span>
          </div>

          <ThinkingPicker field={field} value={form.thinking} onChange={v => set('thinking', v)}
            depth={form.think_budget} onDepth={v => set('think_budget', v)}
            window={Math.min(Number(form.ollama_context), catalogFind(form.ollama_chat_model)?.max_context || Infinity)}
            model={form.ollama_chat_model} recommended={(form.defaults || {}).thinking || 'auto'}
            pending={form.thinking !== saved.thinking || String(form.think_budget || '4096') !== String(saved.think_budget || '4096')} />
        </div>
      </div>

      {visionTooHeavy && !tooHeavy && (
        <div className="text-xs text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-900/20 rounded-lg p-3" role="alert">
          <strong className="block mb-1">Photos will be analyzed slowly on this computer.</strong>
          {catalogFind(visionModel)?.label || visionModel} needs about {visionNeed.toFixed(1)} GB, more than is free next to your system and other apps.
          Expect the CPU near full load and each photo taking minutes.
          <button type="button" onClick={() => set('ollama_vision_model', rec.ollama_vision_model || 'same')} className="block mt-2 font-medium underline focus:outline-none">
            Use the lighter vision model
          </button>
        </div>
      )}
      {tooHeavy && (
        <div className="text-xs text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-900/20 rounded-lg p-3" role="alert">
          <strong className="block mb-1">This will run slowly and use a lot of CPU on this computer.</strong>
          {chatLabel} with a {ctx?.label.replace(' tokens', '')} window needs about {need.toFixed(1)} GB, more than is free next to
          your system and other apps. Expect the CPU near full load, a hot, noisy computer, other apps slowing down, and answers
          taking minutes instead of seconds.
          {catalogFind(rec.ollama_chat_model)?.label && recCtx && ` ${catalogFind(rec.ollama_chat_model).label} with ${recCtx.label.replace(' tokens', '')} runs well on this computer.`}
          <button type="button" onClick={() => setForm(f => ({ ...f, ollama_chat_model: rec.ollama_chat_model, ollama_context: rec.ollama_context, ollama_vision_model: rec.ollama_vision_model || f.ollama_vision_model }))}
                  className="block mt-2 font-medium underline focus:outline-none">
            Use lighter models for this computer
          </button>
        </div>
      )}

      {problem && <p className="text-xs rounded-lg p-2 text-red-700 dark:text-red-400 bg-red-50 dark:bg-red-900/20" role="alert">{problem}</p>}

      <div className="flex flex-col items-start gap-1.5">
        <button type="button" onClick={() => setWizard(true)}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium border border-blue-200 dark:border-blue-800 text-blue-700 dark:text-blue-300 hover:bg-blue-50 dark:hover:bg-blue-900/30 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500">
          <span aria-hidden="true" className="text-base leading-none">+</span> Add your models
        </button>
        <span className="text-xs text-gray-500 dark:text-gray-400">Use models you've already downloaded with Ollama.</span>
      </div>

      <div className="rounded-xl border border-gray-200 dark:border-gray-700 p-4">
        <h4 className="text-lg font-semibold text-gray-800 dark:text-gray-200">In memory now</h4>
        {!catalog?.running ? <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">Ollama isn't running.</p>
          : inMemory.length === 0 ? <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">No models in memory. They load when you ask a question, or with Load.</p>
          : (
            <ul className="mt-2 space-y-2">
              {inMemory.map(m => (
                <li key={m.model} className="flex items-center justify-between gap-3 text-xs">
                  <span className="min-w-0 truncate text-gray-700 dark:text-gray-300">{m.model} <span className="text-gray-500 dark:text-gray-400">({formatBytes(m.size)})</span></span>
                  <button type="button" className={small} disabled={busyModel === m.model} onClick={() => act('/ollama/unload', m.model, 'llm')}>
                    {busyModel === m.model ? 'Unloading…' : 'Unload'}
                  </button>
                </li>
              ))}
            </ul>
          )}
        <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">Loaded models stay in memory until you unload them or quit DocuMind.</p>
      </div>

      {wizard && <AddModelsWizard others={others} running={!!catalog?.running} onRefresh={refresh}
                                  onClose={() => setWizard(false)} onSetUp={setUpModel} />}
    </div>
  );
}

// "Update available" card, top right under the title bar (clear of the chat box). Update now downloads and installs the new version and
// restarts DocuMind; Later hides it until the next launch.
function UpdatePrompt({ update, onLater }) {
  const [phase, setPhase] = useState('ask');        // ask | downloading | installing | failed
  const [progress, setProgress] = useState(null);   // 0..1, or null while the size is unknown
  const [engineStopped, setEngineStopped] = useState(false);

  const start = async () => {
    setPhase('downloading');
    try {
      await installUpdate(update, setProgress, () => { setPhase('installing'); setEngineStopped(true); });
    } catch (err) {
      console.error('Update failed', err);
      setPhase('failed');
    }
  };

  const button = "px-4 py-2 text-sm font-medium rounded-xl border transition-colors focus:outline-none focus-visible:ring-2";
  return (
    <div role="dialog" aria-labelledby="update-title" aria-describedby="update-text"
         className="fixed top-14 right-5 z-[105] w-[22rem] max-w-[calc(100vw-2.5rem)] rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 shadow-2xl p-5 update-pop">
      <div className="flex items-start gap-3">
        <Logo className="w-10 h-10 shrink-0" />
        <div className="min-w-0">
          <h3 id="update-title" className="text-base font-semibold text-gray-900 dark:text-white">
            {phase === 'failed' ? "Update didn't install" : 'Update available'}
          </h3>
          <p id="update-text" className="text-sm text-gray-600 dark:text-gray-300 mt-1">
            {phase === 'ask' && <>DocuMind {update.version} is ready to install. You have {update.currentVersion}. Your documents, chats and settings are kept.</>}
            {phase === 'downloading' && <>Downloading DocuMind {update.version}…</>}
            {phase === 'installing' && <>Installing. DocuMind will restart in a moment.</>}
            {phase === 'failed' && <>You can download DocuMind {update.version} from the website and install it over this version. Your documents, chats and settings are kept.</>}
          </p>
        </div>
      </div>

      {(phase === 'downloading' || phase === 'installing') && (
        <div className="mt-4" aria-live="polite">
          <div className="h-2 rounded-full bg-gray-100 dark:bg-gray-700 overflow-hidden" role="progressbar"
               aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress == null ? undefined : Math.round(progress * 100)}>
            <div className={`h-full rounded-full bg-blue-600 transition-[width] duration-300 ${progress == null && phase === 'downloading' ? 'w-1/3 animate-pulse' : ''}`}
                 style={progress == null && phase === 'downloading' ? undefined : { width: `${Math.round((phase === 'installing' ? 1 : progress) * 100)}%` }} />
          </div>
          {phase === 'downloading' && progress != null && (
            <p className="text-xs text-gray-500 dark:text-gray-400 mt-1.5">{Math.round(progress * 100)}%</p>
          )}
        </div>
      )}

      {phase === 'ask' && (
        <div className="mt-4 flex justify-end gap-2">
          <button type="button" onClick={onLater}
                  className={`${button} border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-red-100 hover:border-red-200 hover:text-red-700 dark:hover:bg-red-900/30 dark:hover:border-red-800 dark:hover:text-red-300 focus-visible:ring-red-400`}>
            Later
          </button>
          <button type="button" onClick={start}
                  className={`${button} border-blue-200 dark:border-blue-800 text-blue-700 dark:text-blue-300 hover:bg-blue-100 hover:border-blue-300 dark:hover:bg-blue-900/30 focus-visible:ring-blue-500`}>
            Update now
          </button>
        </div>
      )}

      {phase === 'failed' && (
        <div className="mt-4 flex justify-end gap-2">
          <button type="button" onClick={engineStopped ? restartApp : onLater}
                  className={`${button} border-gray-200 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-gray-100 dark:hover:bg-gray-700 focus-visible:ring-gray-400`}>
            {engineStopped ? 'Restart DocuMind' : 'Close'}
          </button>
          <button type="button" onClick={() => openLink(DOWNLOAD_PAGE)}
                  className={`${button} inline-flex items-center gap-1.5 border-blue-200 dark:border-blue-800 text-blue-700 dark:text-blue-300 hover:bg-blue-100 dark:hover:bg-blue-900/30 focus-visible:ring-blue-500`}>
            <Download className="w-4 h-4" /> Download
          </button>
        </div>
      )}
    </div>
  );
}


// ---------------------------------------------------------------- chats, search, answers

const TOP_BTN = 'p-1.5 rounded-lg text-gray-500 dark:text-gray-400 hover:bg-gray-200 hover:text-gray-800 dark:hover:bg-gray-800 dark:hover:text-gray-100 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500';

const DEFAULT_QUESTIONS = ["What can you do?", "Show me example use cases", "What file types can you analyze?"];
const newChat = () => ({ id: newSessionId(), title: '', messages: [], saved: false });

// A tab title from the chat's first question (same rule as the engine).
function chatTitle(question, limit = 40) {
  const text = String(question || '').split(/\s+/).filter(Boolean).join(' ');
  if (text.length <= limit) return text;
  const cut = text.slice(0, limit);
  const word = cut.includes(' ') ? cut.slice(0, cut.lastIndexOf(' ')) : cut;
  return word.replace(/[ ,.;:?!]+$/, '') + '…';
}

// Numbered points written on one line ("1. Revenue rose... 2. Gross margin... 3. Net income...")
// go on lines of their own, whatever model wrote the answer. Only a run that counts up from 1 is
// split, so figures like "$9.84 million" or "11.2%" are never touched.
function splitPoints(line) {
  const first = /(^|\s)1\.\s+(?=\S)/.exec(line);
  if (!first) return [line];
  const starts = [first.index + first[1].length];
  for (let n = 2; n < 100; n += 1) {
    const re = new RegExp(`\\s${n}\\.\\s+(?=\\S)`, 'g');
    re.lastIndex = starts[starts.length - 1] + 2;
    const m = re.exec(line);
    if (!m) break;
    starts.push(m.index + 1);
  }
  if (starts.length < 2) return [line];
  const parts = [line.slice(0, starts[0])];
  starts.forEach((at, i) => parts.push(line.slice(at, starts[i + 1])));
  return parts.map(p => p.trim()).filter(Boolean);
}

// A numbered point as its own block: the number hangs at the left, wrapped lines line up with the text.
const pointHtml = (line) => {
  const m = /^(\d{1,2}\.)\s+([\s\S]*)$/.exec(line);
  return m ? `<div class="answer-point"><span class="answer-num">${m[1]}</span><span class="answer-point-text">${m[2]}</span></div>` : line;
};

// Tables in answers: number columns line up on the right, the Total row stands out.
const CELL_NUMBER = /^[-−+]?\(?[$€£₹¥]?\s?-?[\d,]*\.?\d+\s?(%|pts|[kKmMbB])?\)?$/;
const CELL_EMPTY = /^(—|–|-|n\/a|na)?$/i;
function tableHtml(html) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  const table = tpl.content.querySelector('table');
  if (!table) return html;
  const rows = [...table.querySelectorAll('tr')];
  const body = rows.filter(tr => tr.querySelector('td'));
  const width = Math.max(0, ...rows.map(tr => tr.children.length));
  for (let c = 1; c < width; c += 1) {
    const cells = body.map(tr => tr.children[c]).filter(Boolean).map(td => td.textContent.trim());
    const filled = cells.filter(t => !CELL_EMPTY.test(t));
    if (filled.length && filled.filter(t => CELL_NUMBER.test(t)).length >= filled.length * 0.6) {
      rows.forEach(tr => tr.children[c] && tr.children[c].classList.add('num'));
    }
  }
  body.forEach(tr => { if (/^\s*(grand\s+)?(sub)?totals?\b/i.test(tr.children[0]?.textContent || '')) tr.classList.add('total'); });
  return tpl.innerHTML;
}

// The numbers behind a chart line: the table just above it (labels from its first column, one
// series per amount column; change, growth and percent columns are left out).
const parseAmount = (text) => {
  const t = String(text || '').trim();
  if (CELL_EMPTY.test(t) || !CELL_NUMBER.test(t)) return null;
  const neg = /^[-−]|^\(.*\)$/.test(t);
  let v = parseFloat(t.replace(/[^\d.]/g, ''));
  if (Number.isNaN(v)) return null;
  const unit = ((t.match(/[kKmMbB]\)?$/) || [''])[0][0] || '').toLowerCase();
  if (unit === 'k') v *= 1e3; else if (unit === 'm') v *= 1e6; else if (unit === 'b') v *= 1e9;
  return neg ? -v : v;
};
function chartData(html) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  const table = tpl.content.querySelector('table');
  if (!table) return null;
  const rows = [...table.querySelectorAll('tr')].map(tr => [...tr.children].map(td => td.textContent.trim()));
  if (rows.length < 2) return null;
  const [head, ...body0] = rows;
  const body = body0.filter(r => r.length && !/^\s*(grand\s+)?(sub)?totals?\b/i.test(r[0])).slice(0, 24);
  if (!body.length) return null;
  let cols = [];
  for (let c = 1; c < head.length; c += 1) {
    if (/change|growth|diff|variance|%|percent|share|margin|rate|yoy|qoq|trend/i.test(head[c])) continue;
    const vals = body.map(r => r[c]);
    const nums = vals.map(parseAmount);
    const filled = vals.filter(v => !CELL_EMPTY.test(v || ''));
    if (!filled.length || nums.filter(v => v !== null).length < filled.length * 0.6) continue;
    if (filled.filter(v => /%$/.test(v)).length > filled.length / 2) continue;
    cols.push({ c, name: head[c], money: filled.some(v => /[$€£₹¥]/.test(v)), symbol: (filled.join(' ').match(/[$€£₹¥]/) || [''])[0] });
  }
  if (cols.some(k => k.money)) cols = cols.filter(k => k.money);     // amounts, not counts beside them
  cols = cols.slice(0, 4);
  if (!cols.length) return null;
  return {
    labels: body.map(r => r[0]),
    labelName: head[0],
    symbol: cols.find(k => k.symbol)?.symbol || '',
    series: cols.map(k => ({ name: k.name, values: body.map(r => parseAmount(r[k.c]) ?? 0), shown: body.map(r => r[k.c] || '—') })),
  };
}

// Answer HTML in display lines: code blocks and tables stay whole, blank lines become one gap,
// headings and numbered points each get a line of their own, a chart line becomes a chart.
const CHART_LINE = /^\s*\[chart:\s*(bar|line)\s*\|?\s*([^\]]*)\]\s*$/i;
function answerLines(html) {
  const out = [];
  let lastTable = null;
  String(html || '').split(/(<pre[\s\S]*?<\/pre>|<table[\s\S]*?<\/table>)/i).forEach((part) => {
    if (/^<pre/i.test(part)) { out.push({ html: part }); return; }
    if (/^<table/i.test(part)) {
      lastTable = part;
      out.push({ html: `<div class="answer-table">${tableHtml(part)}</div>` });
      return;
    }
    part = part.replace(/\s*(<h[34][^>]*>)/gi, '\n$1').replace(/(<\/h[34]>)\s*/gi, '$1\n');
    part.split('\n').forEach((line) => {
      if (line.trim() === '') {
        if (out.length && !out[out.length - 1].gap) out.push({ gap: true });
      } else if (CHART_LINE.test(line)) {
        const m = CHART_LINE.exec(line);
        const data = lastTable && chartData(lastTable);
        if (data) {
          if (out.length && out[out.length - 1].gap) out.pop();
          out.push({ chart: { type: m[1].toLowerCase(), title: m[2].trim(), data } });
        }
      } else if (/^\s*<h[34]/i.test(line)) {
        if (out.length && out[out.length - 1].gap) out.pop();    // the heading's own spacing is enough
        out.push({ html: line.trim() });
      } else splitPoints(line.trim()).forEach(p => out.push({ html: pointHtml(p) }));
    });
  });
  while (out.length && out[out.length - 1].gap) out.pop();
  while (out.length && out[0].gap) out.shift();
  return out;
}

// Answers appear word by word, each word fading in quickly, like ChatGPT. The pace adapts so a
// long answer still finishes in a few seconds.
const WORD_MS = 28;            // between words in a short answer
const REVEAL_MAX_MS = 4500;    // a long answer still appears within this
const wordStep = (n) => Math.min(WORD_MS, REVEAL_MAX_MS / Math.max(1, n));

// Wrap each word of an HTML fragment in a span with its own animation delay (tags are kept).
function wrapWords(html, start, step) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  let i = start;
  const walk = (node) => {
    [...node.childNodes].forEach((child) => {
      if (child.nodeType === Node.TEXT_NODE) {
        const parts = child.textContent.split(/(\s+)/);
        if (parts.length === 1 && !parts[0]) return;
        const frag = document.createDocumentFragment();
        parts.forEach((part) => {
          if (!part) return;
          if (/^\s+$/.test(part)) { frag.appendChild(document.createTextNode(part)); return; }
          const span = document.createElement('span');
          span.className = 'answer-word';
          span.dataset.w = String(i);
          span.style.animationDelay = `${Math.round(i * step)}ms`;
          span.textContent = part;
          frag.appendChild(span);
          i += 1;
        });
        child.replaceWith(frag);
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        walk(child);
      }
    });
  };
  walk(tpl.content);
  return { html: tpl.innerHTML, next: i };
}

const countWords = (html) => (String(html || '').replace(/<[^>]+>/g, ' ').match(/\S+/g) || []).length;

// While an answer streams in, every new word fades in as it arrives. Each word remembers when it
// first appeared, so re-drawing the answer (several times a second) never restarts or cuts a fade.
const WORD_FADE_MS = 360;
const NEW_WORD_GAP_MS = 22;    // words that arrive together still fade in one after another

function liveWords(lines, births) {
  const now = performance.now();
  let i = 0;
  let queued = Math.max(now, births.lastBirth || 0);
  return lines.map((l) => {
    if (l.gap || l.chart) return l;
    const tpl = document.createElement('template');
    tpl.innerHTML = l.html;
    const walk = (node) => {
      [...node.childNodes].forEach((child) => {
        if (child.nodeType === Node.TEXT_NODE) {
          const parts = child.textContent.split(/(\s+)/);
          if (parts.length === 1 && !parts[0]) return;
          const frag = document.createDocumentFragment();
          parts.forEach((part) => {
            if (!part) return;
            if (/^\s+$/.test(part)) { frag.appendChild(document.createTextNode(part)); return; }
            if (births.at[i] === undefined) {
              queued += NEW_WORD_GAP_MS;
              births.at[i] = queued - NEW_WORD_GAP_MS;
              births.lastBirth = births.at[i];
            }
            const age = now - births.at[i];
            const span = document.createElement('span');
            span.dataset.w = String(i);
            if (age < WORD_FADE_MS) {
              span.className = 'answer-word';
              span.style.animationDelay = `${Math.round(-age)}ms`;   // negative: continue a fade already under way
            }
            span.textContent = part;
            frag.appendChild(span);
            i += 1;
          });
          child.replaceWith(frag);
        } else if (child.nodeType === Node.ELEMENT_NODE) {
          walk(child);
        }
      });
    };
    walk(tpl.content);
    return { html: tpl.innerHTML };
  });
}

// An answer as plain text. While it streams (live), new words fade in as they arrive; an answer that
// arrives in one go (animate) appears word by word. follow() keeps the newest words in view.
// A bar or line chart of a table in an answer, drawn here (no chart library).
const CHART_COLORS = ['#4C7BE0', '#4FA36B', '#E0A24C', '#9A7BE0'];
const niceStep = (range) => {
  const raw = range / 4;
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  return [1, 2, 2.5, 5, 10].map(m => m * mag).find(st => st >= raw) || mag * 10;
};
function AnswerChart({ type, title, data }) {
  const [hover, setHover] = useState(null);
  const W = 760, L = 70, R = 14, T = 14;
  const all = data.series.flatMap(sr => sr.values);
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  const step = niceStep((hi - lo) || 1);
  const yMin = Math.floor(lo / step) * step;
  const yMax = Math.max(yMin + step, Math.ceil(hi / step) * step);
  const ticks = [];
  for (let v = yMin; v <= yMax + step / 2; v += step) ticks.push(v);
  const y = (v) => T + (H - T - B) * (1 - (v - yMin) / (yMax - yMin));
  const n = data.labels.length;
  const groupW = (W - L - R) / n;
  const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });
  const tick = (v) => (v < 0 ? '-' : '') + data.symbol + compact.format(Math.abs(v));
  const maxChars = Math.max(4, Math.floor(groupW / 7.5));
  const rotate = n > 6 && data.labels.some(lb => lb.length > maxChars);
  const B = rotate ? 64 : 30, H = 290 + B;
  const limit = rotate ? 18 : maxChars;
  const short = (str) => (str.length > limit ? str.slice(0, limit - 1) + '…' : str);
  const k = data.series.length;
  const barW = Math.min(46, (groupW * 0.72) / k);
  const name = title || `${data.series.map(sr => sr.name).join(' and ')} by ${data.labelName}`;
  return (
    <figure className="answer-chart my-4" aria-label={name}>
      <figcaption className="text-[17px] font-semibold text-gray-900 dark:text-gray-100 mb-2">{name}</figcaption>
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto text-gray-500 dark:text-gray-400" role="img"
             onMouseLeave={() => setHover(null)}>
          {ticks.map(v => (
            <g key={v}>
              <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="currentColor" strokeOpacity={v === 0 ? 0.35 : 0.15} strokeDasharray={v === 0 ? '' : '3 4'} />
              <text x={L - 10} y={y(v) + 4} textAnchor="end" fontSize="12" fill="currentColor">{tick(v)}</text>
            </g>
          ))}
          {data.labels.map((label, i) => {
            const gx = L + groupW * i;
            return (
              <g key={label + i} onMouseEnter={() => setHover(i)}>
                <rect x={gx} y={T} width={groupW} height={H - T - B} fill="currentColor" fillOpacity={hover === i ? 0.07 : 0} />
                {type === 'bar' && data.series.map((sr, j) => {
                  const v = sr.values[i];
                  const top = y(Math.max(0, v)), bottom = y(Math.min(0, v));
                  return <rect key={j} className="chart-bar" x={gx + (groupW - barW * k) / 2 + j * barW + 1} y={top}
                               width={Math.max(1, barW - 2)} height={Math.max(v === 0 ? 0 : 1.5, bottom - top)} rx="3"
                               fill={CHART_COLORS[j % 4]} style={{ animationDelay: `${i * 40}ms` }} />;
                })}
                <text x={gx + groupW / 2} y={H - B + 18} fontSize="12" fill="currentColor"
                      textAnchor={rotate ? 'end' : 'middle'} transform={rotate ? `rotate(-30 ${gx + groupW / 2} ${H - B + 18})` : undefined}>
                  <title>{label}</title>{short(label)}
                </text>
              </g>
            );
          })}
          {type === 'line' && data.series.map((sr, j) => (
            <g key={j} pointerEvents="none">
              <polyline fill="none" stroke={CHART_COLORS[j % 4]} strokeWidth="2.5" strokeLinejoin="round"
                        points={sr.values.map((v, i) => `${L + groupW * (i + 0.5)},${y(v)}`).join(' ')} />
              {sr.values.map((v, i) => <circle key={i} cx={L + groupW * (i + 0.5)} cy={y(v)} r={hover === i ? 5 : 3.5} fill={CHART_COLORS[j % 4]} />)}
            </g>
          ))}
        </svg>
        {hover !== null && (
          <div className="absolute top-2 pointer-events-none rounded-lg bg-white/95 dark:bg-gray-800/95 border border-gray-200 dark:border-gray-700 shadow-lg px-3 py-2 text-xs text-gray-800 dark:text-gray-100 whitespace-nowrap"
               style={{ left: `${((L + groupW * (hover + 0.5)) / W) * 100}%`, transform: `translateX(${hover >= n / 2 ? '-105%' : '5%'})` }}>
            <div className="font-semibold mb-1">{data.labels[hover]}</div>
            {data.series.map((sr, j) => (
              <div key={j} className="flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full" style={{ background: CHART_COLORS[j % 4] }} />
                <span className="text-gray-500 dark:text-gray-400">{sr.name}</span>
                <span className="ml-auto pl-3 font-medium tabular-nums">{sr.shown[hover]}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      {k > 1 && (
        <div className="mt-1 flex flex-wrap justify-center gap-x-5 gap-y-1 text-xs text-gray-600 dark:text-gray-300">
          {data.series.map((sr, j) => (
            <span key={j} className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full" style={{ background: CHART_COLORS[j % 4] }} />{sr.name}
            </span>
          ))}
        </div>
      )}
    </figure>
  );
}

function AnswerText({ html, animate, live, follow }) {
  const lines = useMemo(() => answerLines(html), [html]);
  const ref = useRef(null);
  const births = useRef({ at: [], lastBirth: 0 });
  const shown = useMemo(() => {
    if (live) return liveWords(lines, births.current);
    if (!animate) return lines;
    const step = wordStep(countWords(html));
    let n = 0;
    return lines.map((l) => {
      if (l.gap || l.chart) return l;
      const w = wrapWords(l.html, n, step);
      n = w.next;
      return { html: w.html };
    });
  }, [lines, animate, live, html]);
  // Streaming: keep the newest word in view after every update.
  useEffect(() => {
    if (!live || !follow) return;
    const words = ref.current?.querySelectorAll('[data-w]');
    if (words && words.length) follow(words[words.length - 1]);
  }, [live, html]);
  // Arrived in one go: follow the words as they appear.
  useEffect(() => {
    if (live || !animate || !follow) return undefined;
    const total = countWords(html);
    const step = wordStep(total);
    const t0 = performance.now();
    const timer = setInterval(() => {
      const at = Math.min(total - 1, Math.floor((performance.now() - t0) / step));
      const el = ref.current?.querySelector(`[data-w="${at}"]`);
      if (el) follow(el);
      if (at >= total - 1) clearInterval(timer);
    }, 120);
    return () => clearInterval(timer);
  }, [animate, live, html]);
  return (
    <div ref={ref} className="chat-answer w-full text-[15px] leading-7 text-gray-800 dark:text-gray-200">
      {shown.map((l, i) => (l.gap
        ? <div key={i} className="h-3" aria-hidden="true" />
        : l.chart ? <AnswerChart key={i} {...l.chart} />
        : <div key={i} dangerouslySetInnerHTML={{ __html: l.html }} />))}
    </div>
  );
}

// Chat tabs in the top bar. The close button shows on hover, at the tab's right end.
// When tabs don't fit, an arrow at either end (over a fade) moves one tab at a time.
const TAB_STEP = 172;   // tab width (168) + gap (4)
function ChatTabs({ chats, activeId, onSelect, onClose, onRename, onPin }) {
  const listRef = useRef(null);
  const [menuFor, setMenuFor] = useState(null);
  const [renaming, setRenaming] = useState(null);
  const [edges, setEdges] = useState({ left: false, right: false });
  const measure = () => {
    const el = listRef.current;
    if (!el) return;
    const max = el.scrollWidth - el.clientWidth;
    setEdges({ left: el.scrollLeft > 2, right: el.scrollLeft < max - 2 });
  };
  useEffect(() => {
    const el = listRef.current;
    if (!el) return undefined;
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [chats.length]);
  useEffect(() => {
    listRef.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' });
  }, [activeId, chats.length]);
  const slide = (dir) => {
    const el = listRef.current;
    if (!el) return;
    const max = el.scrollWidth - el.clientWidth;
    const target = Math.max(0, Math.min(max, (Math.round(el.scrollLeft / TAB_STEP) + dir) * TAB_STEP));
    el.scrollTo({ left: target, behavior: 'smooth' });
  };
  const arrowBtn = 'w-7 h-7 flex items-center justify-center rounded-md text-gray-600 dark:text-gray-300 bg-gray-50 dark:bg-gray-950 hover:bg-gray-200 dark:hover:bg-gray-800 hover:text-gray-900 dark:hover:text-white transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500';
  return (
    <div data-tauri-drag-region className="flex-1 min-w-0 h-full flex items-center">
      <div className="relative min-w-0 flex">
        <div
          ref={listRef}
          onScroll={measure}
          role="tablist"
          aria-label="Chats"
          className="flex items-center gap-1 overflow-x-auto hide-scrollbar min-w-0 px-1 py-1.5 scroll-px-10"
        >
          {[...chats.filter(c => c.pinned), ...chats.filter(c => !c.pinned)].map((c) => {
            const active = c.id === activeId;
            const title = c.title || 'New chat';
            return (
              <div key={c.id} className="group/tab relative shrink-0 tab-in">
                {renaming === c.id ? (
                  <InlineRename
                    value={c.title || ''}
                    label="Chat name"
                    maxLength={80}
                    onSave={(t) => { setRenaming(null); onRename(c.id, t); }}
                    onCancel={() => setRenaming(null)}
                    className="h-8 w-[168px] px-3 rounded-[10px] border border-blue-500 bg-white dark:bg-gray-900 text-[13px] text-gray-900 dark:text-gray-100 ring-2 ring-blue-500/25 focus:outline-none"
                  />
                ) : (
                <button
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => onSelect(c.id)}
                  onDoubleClick={() => setRenaming(c.id)}
                  title={c.pinned ? `${title} (pinned)` : title}
                  className={`h-8 w-[168px] ${c.pinned ? 'pl-2' : 'pl-3'} pr-7 rounded-[10px] border text-[13px] text-left flex items-center gap-1.5 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                    active
                      ? 'bg-white dark:bg-gray-900 text-gray-900 dark:text-gray-100 font-medium border-gray-200 dark:border-gray-800 shadow-[0_1px_2px_rgba(0,0,0,0.05)]'
                      : 'border-transparent text-gray-500 dark:text-gray-400 hover:bg-gray-200/70 dark:hover:bg-gray-800/70 hover:text-gray-800 dark:hover:text-gray-200'
                  }`}
                >
                  {c.pinned && <Pin aria-label="Pinned" className="w-3.5 h-3.5 shrink-0 rotate-45 text-blue-600 dark:text-blue-400" />}
                  <span className="truncate">{title}</span>
                </button>
                )}
                {renaming !== c.id && (
                  <div className={`absolute right-1 top-1/2 -translate-y-1/2 ${menuFor === c.id ? '' : 'opacity-0 group-hover/tab:opacity-100 focus-within:opacity-100'} transition-opacity`}>
                    <ActionMenu
                      label={`Options for ${title}`}
                      onOpenChange={(o) => setMenuFor(o ? c.id : null)}
                      buttonClassName="p-0.5 rounded-md text-gray-400 hover:text-gray-700 dark:hover:text-gray-200 hover:bg-gray-200 dark:hover:bg-gray-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
                      items={[
                        c.pinned
                          ? { label: 'Unpin', icon: PinOff, onSelect: () => onPin(c.id, false) }
                          : { label: 'Pin', icon: Pin, onSelect: () => onPin(c.id, true) },
                        { label: 'Rename', icon: Pencil, onSelect: () => setRenaming(c.id) },
                        { label: 'Delete', icon: Trash2, danger: true, onSelect: () => onClose(c.id) },
                      ]}
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>
        <div className={`absolute inset-y-0 left-0 flex items-center pr-8 bg-gradient-to-r from-gray-50 from-40% to-transparent dark:from-gray-950 transition-opacity duration-200 ${edges.left ? 'opacity-100' : 'opacity-0 pointer-events-none'}`}>
          <button type="button" onClick={() => slide(-1)} className={arrowBtn} aria-label="Earlier chats" title="Earlier chats" tabIndex={edges.left ? 0 : -1}>
            <ChevronLeft className="w-4 h-4" />
          </button>
        </div>
        <div className={`absolute inset-y-0 right-0 flex items-center pl-8 bg-gradient-to-l from-gray-50 from-40% to-transparent dark:from-gray-950 transition-opacity duration-200 ${edges.right ? 'opacity-100' : 'opacity-0 pointer-events-none'}`}>
          <button type="button" onClick={() => slide(1)} className={arrowBtn} aria-label="More chats" title="More chats" tabIndex={edges.right ? 0 : -1}>
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>
      <div data-tauri-drag-region className="flex-1 h-full min-w-[24px]" />
    </div>
  );
}

const MAX_DROP_ZIPS = 5;
const MAX_DROP_FOLDERS = 5;
const DROP_SKIP_DIRS = new Set(['node_modules', '__pycache__', '__macosx', 'venv', '.venv', 'dist', 'build']);

// Browser drop: every file in the dropped files and folders (sub-folders too), each named by its path.
async function filesFromEntries(entries) {
  const folders = entries.filter(e => e.isDirectory);
  const zips = entries.filter(e => e.isFile && /\.zip$/i.test(e.name));
  if (folders.length > MAX_DROP_FOLDERS) return { error: `You dropped ${folders.length} folders. Drop up to ${MAX_DROP_FOLDERS} at a time.` };
  if (zips.length > MAX_DROP_ZIPS) return { error: `You dropped ${zips.length} ZIP files. Drop up to ${MAX_DROP_ZIPS} at a time.` };
  const out = [];
  const fileOf = (entry) => new Promise((res) => entry.file(res, () => res(null)));
  const readAll = (dir) => new Promise((res) => {
    const reader = dir.createReader();
    const all = [];
    const next = () => reader.readEntries((batch) => { if (!batch.length) res(all); else { all.push(...batch); next(); } }, () => res(all));
    next();
  });
  const walk = async (entry, prefix) => {
    if (entry.name.startsWith('.')) return;
    if (entry.isFile) {
      const f = await fileOf(entry);
      if (f) { if (prefix) f.relPath = prefix + entry.name; out.push(f); }
    } else if (entry.isDirectory && !DROP_SKIP_DIRS.has(entry.name.toLowerCase())) {
      for (const child of await readAll(entry)) await walk(child, `${prefix}${entry.name}/`);
    }
  };
  for (const entry of entries) await walk(entry, '');
  return out;
}

// Shown over the whole window while files are dragged over it.
function DropOverlay({ show }) {
  return (
    <div
      aria-hidden={!show}
      className={`fixed inset-0 z-[200] flex items-center justify-center pointer-events-none transition-[opacity,backdrop-filter] duration-200 ease-out ${
        show ? 'opacity-100 backdrop-blur-md' : 'opacity-0 backdrop-blur-0'
      } bg-white/55 dark:bg-gray-950/60`}
    >
      <div className={`flex flex-col items-center transition-transform duration-300 ease-[cubic-bezier(0.34,1.4,0.64,1)] motion-reduce:transition-none ${show ? 'scale-100' : 'scale-90'}`}>
        <div className="relative h-28 w-56">
          {[
            { Icon: ImageIcon, cls: 'left-1 top-5 -rotate-[14deg]', tone: 'text-emerald-600 dark:text-emerald-400' },
            { Icon: Folder, cls: 'right-1 top-5 rotate-[14deg]', tone: 'text-amber-500 dark:text-amber-400' },
            { Icon: FileText, cls: 'left-1/2 -translate-x-1/2 top-0 z-10', tone: 'text-blue-600 dark:text-blue-400' },
          ].map(({ Icon, cls, tone }, i) => (
            <div
              key={i}
              className={`absolute ${cls} w-[86px] h-[86px] rounded-[22px] bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-800 shadow-[0_10px_30px_-8px_rgba(15,23,42,0.25)] flex items-center justify-center`}
            >
              <Icon className={`w-10 h-10 ${tone}`} strokeWidth={1.75} />
            </div>
          ))}
        </div>
        <p className="mt-6 text-2xl font-semibold text-gray-900 dark:text-gray-50">Drop files here</p>
        <p className="mt-1.5 text-sm text-gray-600 dark:text-gray-400">Files, folders or ZIPs, up to {MAX_DROP_ZIPS} ZIPs and {MAX_DROP_FOLDERS} folders at a time</p>
      </div>
    </div>
  );
}

// While the AI reasons before answering: "Thinking... 12s", with a soft shimmer on the word.
function ThinkingNow({ since, progress }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick(n => n + 1), 1000);
    return () => clearInterval(t);
  }, []);
  const secs = Math.max(0, Math.floor((Date.now() - (since || Date.now())) / 1000));
  const pct = progress && progress.total ? Math.min(100, Math.round((progress.done / progress.total) * 100)) : null;
  return (
    <div className="min-h-7 flex flex-col justify-center gap-1.5" role="status" aria-live="polite">
      <div className="flex items-center gap-2 text-sm">
        <span className="thinking-shimmer font-medium">{progress ? `${progress.label}…` : 'Thinking…'}</span>
        <span className="tabular-nums text-xs text-gray-400 dark:text-gray-500">{secs}s</span>
      </div>
      {pct !== null && (
        <div className="w-56 h-1 rounded-full bg-gray-200 dark:bg-gray-800 overflow-hidden" aria-hidden="true">
          <div className="h-full rounded-full bg-blue-500 transition-[width] duration-500 ease-out" style={{ width: `${Math.max(4, pct)}%` }} />
        </div>
      )}
    </div>
  );
}

const fileExt = (name) => (String(name).match(/\.([A-Za-z0-9]+)$/) || [, ''])[1].toLowerCase();
function DocIcon({ name, className }) {
  const ext = fileExt(name);
  if (['xlsx', 'xls', 'csv'].includes(ext)) return <FileSpreadsheet className={className} />;
  if (IMAGE_EXT_RE.test(name)) return <ImageIcon className={className} />;
  return <FileText className={className} />;
}

// Search indexed documents by name or extension (".pdf" or "pdf"). Empty search: the 5 newest.
function DocSearch({ documents, onClose, onPick, onUpload }) {
  const [q, setQ] = useState('');
  const [sel, setSel] = useState(0);
  const listRef = useRef(null);
  const query = q.trim().toLowerCase();
  const newestFirst = useMemo(() => [...documents].reverse(), [documents]);
  const results = useMemo(() => {
    if (!query) return newestFirst.slice(0, 5);
    if (query.startsWith('.')) {
      const ext = query.slice(1);
      return newestFirst.filter(d => ext ? fileExt(d.name).startsWith(ext) : true);
    }
    return newestFirst.filter(d => d.name.toLowerCase().includes(query));
  }, [query, newestFirst]);
  useEffect(() => { setSel(0); }, [query]);
  useEffect(() => {
    listRef.current?.querySelector(`[data-idx="${sel}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [sel]);
  const onKey = (e) => {
    if (e.key === 'Escape') { e.preventDefault(); onClose(); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); setSel(i => Math.min(results.length - 1, i + 1)); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setSel(i => Math.max(0, i - 1)); }
    else if (e.key === 'Enter' && results[sel]) { e.preventDefault(); onPick(results[sel]); }
  };
  return (
    <div className="fixed inset-0 z-[110] flex items-start justify-center bg-black/40 backdrop-blur-sm px-4 pt-[14vh] modal-fade" onMouseDown={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Search documents"
           className="w-full max-w-xl bg-white dark:bg-gray-900 rounded-2xl shadow-2xl border border-gray-200 dark:border-gray-800 overflow-hidden modal-pop"
           onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 px-4 border-b border-gray-200 dark:border-gray-800">
          <Search className="w-4 h-4 text-gray-400 shrink-0" />
          <input
            autoFocus
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={onKey}
            placeholder="Search documents by name or type, like .pdf"
            aria-label="Search documents"
            className="flex-1 h-12 bg-transparent text-[15px] text-gray-900 dark:text-gray-100 placeholder:text-gray-400 focus:outline-none"
          />
          <kbd className="hidden sm:block text-[11px] text-gray-400 border border-gray-200 dark:border-gray-700 rounded px-1.5 py-0.5">Esc</kbd>
        </div>
        <div className="px-2 py-2 max-h-[50vh] overflow-y-auto" ref={listRef}>
          {documents.length === 0 ? (
            <div className="px-3 py-8 text-center">
              <p className="text-sm text-gray-500 dark:text-gray-400">No documents indexed yet.</p>
              <button type="button" onClick={onUpload} className="mt-3 text-sm font-medium text-blue-600 dark:text-blue-400 hover:underline focus:outline-none">Upload files</button>
            </div>
          ) : results.length === 0 ? (
            <p className="px-3 py-8 text-center text-sm text-gray-500 dark:text-gray-400">No documents match “{q.trim()}”.</p>
          ) : (
            <>
              <p className="px-3 pt-1 pb-2 text-xs font-medium text-gray-500 dark:text-gray-400">
                {query ? `${results.length} ${results.length === 1 ? 'document' : 'documents'}` : 'Recently indexed'}
              </p>
              {results.map((d, i) => (
                <button
                  key={d.id}
                  type="button"
                  data-idx={i}
                  onMouseMove={() => setSel(i)}
                  onClick={() => onPick(d)}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-left focus:outline-none ${i === sel ? 'bg-gray-100 dark:bg-gray-800' : ''}`}
                >
                  <DocIcon name={d.name} className="w-4 h-4 text-gray-400 shrink-0" />
                  <span className="flex-1 min-w-0 truncate text-sm text-gray-900 dark:text-gray-100">{d.name}</span>
                  {fileExt(d.name) && (
                    <span className="shrink-0 text-[11px] font-medium text-gray-500 dark:text-gray-400 bg-gray-100 dark:bg-gray-800 rounded px-1.5 py-0.5">{fileExt(d.name).toUpperCase()}</span>
                  )}
                </button>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
  );
}



// ---------------------------------------------------------------- menus, rename, genie windows

// A ⋮ button with a small dropdown. The list is drawn in a portal with fixed position,
// so scrolling lists and the tab strip can't clip it.
function ActionMenu({ label, items, buttonClassName = '', onOpenChange }) {
  const [open, setOpenState] = useState(false);
  const [pos, setPos] = useState(null);
  const btnRef = useRef(null);
  const menuRef = useRef(null);
  const setOpen = (v) => { setOpenState(v); if (onOpenChange) onOpenChange(v); };
  useLayoutEffect(() => {
    if (!open || !btnRef.current) return;
    const r = btnRef.current.getBoundingClientRect();
    const w = 184;
    const h = items.length * 38 + 12;
    const top = window.innerHeight - r.bottom > h + 8 ? r.bottom + 6 : Math.max(8, r.top - h - 6);
    const left = Math.max(8, Math.min(r.right - w, window.innerWidth - w - 8));
    setPos({ top, left, width: w });
  }, [open]);
  useEffect(() => {
    if (!open) return undefined;
    menuRef.current?.querySelector('[role="menuitem"]')?.focus();
    const onDown = (e) => {
      if (menuRef.current?.contains(e.target) || btnRef.current?.contains(e.target)) return;
      setOpen(false);
    };
    const onKey = (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); btnRef.current?.focus(); }
    };
    const onMove = (e) => { if (!menuRef.current?.contains(e.target)) setOpen(false); };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey, true);
    document.addEventListener('scroll', onMove, true);
    window.addEventListener('resize', onMove);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey, true);
      document.removeEventListener('scroll', onMove, true);
      window.removeEventListener('resize', onMove);
    };
  }, [open]);
  const onMenuKey = (e) => {
    const all = [...(menuRef.current?.querySelectorAll('[role="menuitem"]') || [])];
    const i = all.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); all[(i + 1) % all.length]?.focus(); }
    if (e.key === 'ArrowUp') { e.preventDefault(); all[(i - 1 + all.length) % all.length]?.focus(); }
  };
  return (
    <>
      <button
        ref={btnRef}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={label}
        title={label}
        onClick={(e) => { e.stopPropagation(); setOpen(!open); }}
        onMouseDown={(e) => e.stopPropagation()}
        className={`${buttonClassName} ${open ? '!opacity-100' : ''}`}
      >
        <MoreVertical className="w-4 h-4" />
      </button>
      {open && pos && createPortal(
        <div
          ref={menuRef}
          role="menu"
          aria-label={label}
          onKeyDown={onMenuKey}
          style={{ position: 'fixed', top: pos.top, left: pos.left, width: pos.width }}
          className="z-[140] py-1.5 bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-xl shadow-xl menu-pop"
        >
          {items.map((it) => {
            const Icon = it.icon;
            return (
              <button
                key={it.label}
                type="button"
                role="menuitem"
                onClick={(e) => { e.stopPropagation(); setOpen(false); it.onSelect(); }}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm text-left focus:outline-none ${
                  it.danger
                    ? 'text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-900/20 focus-visible:bg-red-50 dark:focus-visible:bg-red-900/20'
                    : 'text-gray-700 dark:text-gray-200 hover:bg-gray-100 dark:hover:bg-gray-700 focus-visible:bg-gray-100 dark:focus-visible:bg-gray-700'
                }`}
              >
                {Icon && <Icon className="w-4 h-4 shrink-0" />}
                {it.label}
              </button>
            );
          })}
        </div>,
        document.body
      )}
    </>
  );
}

// Rename in place: Enter or clicking away saves, Esc cancels.
function InlineRename({ value, onSave, onCancel, className, maxLength = 120, label }) {
  const [text, setText] = useState(value);
  const ref = useRef(null);
  const done = useRef(false);
  useEffect(() => { ref.current?.focus(); ref.current?.select(); }, []);
  const finish = (save) => {
    if (done.current) return;
    done.current = true;
    const t = text.trim();
    if (save && t && t !== value) onSave(t); else onCancel();
  };
  return (
    <input
      ref={ref}
      value={text}
      aria-label={label}
      maxLength={maxLength}
      onChange={(e) => setText(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === 'Enter') { e.preventDefault(); finish(true); }
        else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); }
      }}
      onBlur={() => finish(true)}
      onClick={(e) => e.stopPropagation()}
      onMouseDown={(e) => e.stopPropagation()}
      className={className}
    />
  );
}

const prefersReducedMotion = () => typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

// A window that opens out of `origin` (the file's card) like the macOS genie effect, sideways:
// the side facing the card is pinched while the window flows out and grows. Closing runs it backwards.
// Close with the × (children get close()), Esc, or a click outside the window.
function GenieWindow({ origin, onClosed, labelledBy, width, height, children }) {
  const winRef = useRef(null);
  const backRef = useRef(null);
  const closing = useRef(false);
  const frames = () => {
    const el = winRef.current;
    const r = el.getBoundingClientRect();
    const o = origin || { left: 0, top: window.innerHeight / 2 - 24, width: 48, height: 48 };
    const dx = o.left + o.width / 2 - r.left;
    const dy = o.top + o.height / 2 - (r.top + r.height / 2);
    const sy = Math.max(0.05, Math.min(1, o.height / r.height));
    return [
      { offset: 0, transform: `translate(${dx}px, ${dy}px) scale(0.03, ${sy})`, clipPath: 'polygon(0% 46%, 100% 0%, 100% 100%, 0% 54%)', opacity: 0 },
      { offset: 0.1, opacity: 1 },
      { offset: 0.55, transform: `translate(${dx * 0.32}px, ${dy * 0.2}px) scale(0.6, 0.9)`, clipPath: 'polygon(0% 24%, 100% 0%, 100% 100%, 0% 76%)', opacity: 1 },
      { offset: 1, transform: 'translate(0px, 0px) scale(1, 1)', clipPath: 'polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)', opacity: 1 },
    ];
  };
  useLayoutEffect(() => {
    const el = winRef.current;
    if (!el?.animate) return;
    backRef.current?.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 320, easing: 'ease-out' });
    if (prefersReducedMotion()) el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 180 });
    else el.animate(frames(), { duration: 560, easing: 'cubic-bezier(0.22, 0.85, 0.3, 1)' });
  }, []);
  const close = () => {
    if (closing.current) return;
    closing.current = true;
    const el = winRef.current;
    if (!el?.animate) { onClosed(); return; }
    backRef.current?.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, easing: 'ease-in', fill: 'forwards' });
    const anim = prefersReducedMotion()
      ? el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 160, fill: 'forwards' })
      : el.animate(frames().reverse().map(f => ({ ...f, offset: 1 - f.offset })), { duration: 440, easing: 'cubic-bezier(0.6, 0, 0.8, 0.3)', fill: 'forwards' });
    anim.onfinish = onClosed;
  };
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') { e.preventDefault(); close(); } };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  return createPortal(
    <div className="fixed inset-0 z-[115]">
      <div ref={backRef} className="absolute inset-0 bg-black/40 backdrop-blur-[2px]" onMouseDown={close} />
      <div className="absolute inset-0 flex items-center justify-center pointer-events-none px-4">
        <div
          ref={winRef}
          role="dialog"
          aria-modal="true"
          aria-labelledby={labelledBy}
          style={{ width, height, transformOrigin: 'left center' }}
          className="pointer-events-auto max-w-[94vw] flex flex-col bg-gray-100 dark:bg-gray-900 rounded-2xl border border-gray-200 dark:border-gray-800 shadow-2xl overflow-hidden"
        >
          {children(close)}
        </div>
      </div>
    </div>,
    document.body
  );
}

function ViewerTop({ id, title, onClose }) {
  return (
    <div className="h-12 shrink-0 grid grid-cols-[1fr_auto_1fr] items-center gap-3 px-3">
      <span />
      <h3 id={id} className="max-w-[56ch] truncate text-sm font-semibold text-gray-800 dark:text-gray-100" title={title}>{title}</h3>
      <button type="button" onClick={onClose} aria-label="Close viewer" title="Close"
              className="justify-self-end p-1.5 rounded-lg text-gray-500 dark:text-gray-400 hover:bg-gray-200 dark:hover:bg-gray-800 hover:text-gray-800 dark:hover:text-gray-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500">
        <X className="w-[18px] h-[18px]" />
      </button>
    </div>
  );
}

// Fetch a file part (PDF page, image) with the engine's token and show it as an object URL.
function useBlobUrl(path, enabled) {
  const [url, setUrl] = useState(null);
  useEffect(() => {
    if (!enabled || !path) return undefined;
    let alive = true;
    let made = null;
    api(path).then(r => (r.ok ? r.blob() : null)).then(b => {
      if (!alive || !b) return;
      made = URL.createObjectURL(b);
      setUrl(made);
    }).catch(() => {});
    return () => { alive = false; if (made) URL.revokeObjectURL(made); };
  }, [path, enabled]);
  return url;
}

const VIEW_BASE = 680;    // page width in CSS pixels at 100%
const ZOOMS = [0.5, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3];

function PdfPage({ base, index, size, zoom, scrollerRef }) {
  const ref = useRef(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) setSeen(true); },
      { root: scrollerRef.current, rootMargin: '800px 0px' });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  const k = VIEW_BASE / 612;                         // CSS px per PDF point at 100%
  const dpr = window.devicePixelRatio || 1;
  const want = k * zoom * dpr;
  const scale = want <= 1.6 ? 1.6 : want <= 2.4 ? 2.4 : want <= 3.2 ? 3.2 : 4;
  const url = useBlobUrl(`${base}/page/${index}?scale=${scale}`, seen);
  const w = size[0] * k * zoom;
  const h = size[1] * k * zoom;
  return (
    <div ref={ref} data-page={index + 1} style={{ width: w, height: h }} className="shrink-0 bg-white shadow-md rounded-sm overflow-hidden">
      {url
        ? <img src={url} alt={`Page ${index + 1}`} draggable={false} className="w-full h-full select-none" />
        : <div className="w-full h-full flex items-center justify-center text-xs text-gray-400">Loading page {index + 1}…</div>}
    </div>
  );
}

function ImagePage({ base, zoom }) {
  const url = useBlobUrl(`${base}/file`, true);
  const [nat, setNat] = useState(null);
  const w = nat ? Math.min(nat[0], VIEW_BASE) * zoom : VIEW_BASE * zoom;
  return (
    <div data-page={1} className="shrink-0 bg-white shadow-md rounded-sm overflow-hidden" style={{ width: w }}>
      {url
        ? <img src={url} alt="" draggable={false} onLoad={(e) => setNat([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} className="w-full h-auto block select-none" />
        : <div className="h-64 flex items-center justify-center text-xs text-gray-400">Loading…</div>}
    </div>
  );
}

const viewerWidth = (name) => {
  const ext = fileExt(name);
  if (['xlsx', 'csv', 'tsv'].includes(ext)) return 'min(1080px, 94vw)';
  return 'min(780px, 94vw)';
};

// "View file": the original file, page by page, with zoom and page navigation.
function FileViewer({ doc, sessionId, origin, onClosed }) {
  const base = `/session/${sessionId}/document/${doc.id}`;
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);
  const [zoom, setZoom] = useState(1);
  const [current, setCurrent] = useState(1);
  const [pageText, setPageText] = useState('');
  const [badPage, setBadPage] = useState(false);
  const scrollerRef = useRef(null);
  const anchor = useRef(null);
  useEffect(() => {
    let alive = true;
    apiJson(`${base}/view`).then(({ ok, data }) => {
      if (!alive) return;
      if (ok) setInfo(data); else setError(data.detail || 'This file can’t be shown.');
    }).catch(() => alive && setError('This file can’t be shown.'));
    return () => { alive = false; };
  }, [base]);
  const total = info ? info.pages.length : 0;

  // Zoom keeps the middle of the view in place.
  const changeZoom = (next) => {
    const el = scrollerRef.current;
    if (el) anchor.current = { y: (el.scrollTop + el.clientHeight / 2) / Math.max(1, el.scrollHeight), x: (el.scrollLeft + el.clientWidth / 2) / Math.max(1, el.scrollWidth) };
    setZoom(z => Math.min(3, Math.max(0.5, typeof next === 'function' ? next(z) : next)));
  };
  useLayoutEffect(() => {
    const el = scrollerRef.current;
    if (!el || !anchor.current) return;
    el.scrollTop = anchor.current.y * el.scrollHeight - el.clientHeight / 2;
    el.scrollLeft = anchor.current.x * el.scrollWidth - el.clientWidth / 2;
    anchor.current = null;
  }, [zoom]);
  const stepZoom = (dir) => changeZoom(z => {
    if (dir > 0) return ZOOMS.find(v => v > z + 0.001) || 3;
    return [...ZOOMS].reverse().find(v => v < z - 0.001) || 0.5;
  });
  // Pinch on a trackpad, or Ctrl/Cmd + scroll wheel.
  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return undefined;
    const onWheel = (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      changeZoom(z => z * Math.exp(-e.deltaY * 0.0025));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [info]);
  useEffect(() => {
    const onKey = (e) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      if (e.key === '=' || e.key === '+') { e.preventDefault(); stepZoom(1); }
      else if (e.key === '-') { e.preventDefault(); stepZoom(-1); }
      else if (e.key === '0') { e.preventDefault(); changeZoom(1); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  const onScroll = () => {
    const el = scrollerRef.current;
    if (!el) return;
    const line = el.scrollTop + el.clientHeight * 0.35;
    let page = 1;
    el.querySelectorAll('[data-page]').forEach(p => { if (p.offsetTop <= line) page = Number(p.dataset.page); });
    setCurrent(page);
  };
  const goTo = () => {
    const n = parseInt(pageText, 10);
    const el = scrollerRef.current?.querySelector(`[data-page="${n}"]`);
    if (!el || !(n >= 1 && n <= total)) {
      setBadPage(true);
      setTimeout(() => setBadPage(false), 900);
      return;
    }
    scrollerRef.current.scrollTop = el.offsetTop - 16;
    setCurrent(n);
  };
  return (
    <GenieWindow origin={origin} onClosed={onClosed} labelledBy="viewer-title" width={viewerWidth(doc.name)} height="min(90vh, 1100px)">
      {(close) => (
        <>
          <ViewerTop id="viewer-title" title={doc.name} onClose={close} />
          <div ref={scrollerRef} onScroll={onScroll} className="flex-1 min-h-0 mx-3 rounded-xl bg-gray-200/80 dark:bg-black/50 overflow-auto">
            {error ? (
              <div className="h-full flex items-center justify-center p-8 text-center text-sm text-gray-600 dark:text-gray-300">{error}</div>
            ) : !info ? (
              <div className="h-full flex items-center justify-center text-sm text-gray-500 dark:text-gray-400">Opening…</div>
            ) : (
              <div className="min-w-full w-max flex flex-col items-center gap-5 p-6">
                {info.kind === 'pdf' && info.pages.map((size, i) => (
                  <PdfPage key={i} base={base} index={i} size={size} zoom={zoom} scrollerRef={scrollerRef} />
                ))}
                {info.kind === 'image' && <ImagePage base={base} zoom={zoom} />}
                {info.kind === 'html' && info.pages.map((html, i) => (
                  <div key={i} data-page={i + 1}
                       className="doc-page shrink-0 bg-white text-gray-900 shadow-md rounded-sm"
                       style={{ width: VIEW_BASE * zoom, minHeight: total > 1 ? VIEW_BASE * zoom * 0.6 : undefined, fontSize: 15 * zoom, padding: `${40 * zoom}px ${48 * zoom}px` }}
                       dangerouslySetInnerHTML={{ __html: html }} />
                ))}
              </div>
            )}
          </div>
          <div className="h-12 shrink-0 grid grid-cols-[1fr_auto_1fr] items-center gap-3 px-3">
            <label className="flex items-center gap-2 text-xs font-medium text-gray-600 dark:text-gray-300">
              Navigate:
              <input
                value={pageText}
                onChange={(e) => setPageText(e.target.value.replace(/\D/g, '').slice(0, 5))}
                onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); goTo(); } }}
                inputMode="numeric"
                placeholder="Page no."
                aria-label="Go to page number"
                disabled={!info}
                className={`w-24 h-7 px-2.5 rounded-lg border bg-white dark:bg-gray-800 text-xs text-gray-900 dark:text-gray-100 placeholder:text-gray-400 focus:outline-none focus:ring-2 transition-colors ${
                  badPage ? 'border-red-400 ring-2 ring-red-400/40' : 'border-gray-300 dark:border-gray-700 focus:ring-blue-500/40 focus:border-blue-500'
                }`}
              />
            </label>
            <span className="text-xs text-gray-600 dark:text-gray-300 tabular-nums" aria-live="polite">
              {total > 1 ? `Page ${current} of ${total}` : ''}
            </span>
            <div className="justify-self-end flex items-center gap-1">
              <button type="button" onClick={() => stepZoom(-1)} disabled={!info || zoom <= 0.5} aria-label="Zoom out" title="Zoom out"
                      className="p-1.5 rounded-lg text-gray-600 dark:text-gray-300 hover:bg-gray-200 dark:hover:bg-gray-800 disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500">
                <ZoomOut className="w-4 h-4" />
              </button>
              <button type="button" onClick={() => changeZoom(1)} disabled={!info} title="Reset zoom"
                      className="w-12 text-xs tabular-nums text-gray-600 dark:text-gray-300 rounded-lg py-1 hover:bg-gray-200 dark:hover:bg-gray-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500">
                {Math.round(zoom * 100)}%
              </button>
              <button type="button" onClick={() => stepZoom(1)} disabled={!info || zoom >= 3} aria-label="Zoom in" title="Zoom in"
                      className="p-1.5 rounded-lg text-gray-600 dark:text-gray-300 hover:bg-gray-200 dark:hover:bg-gray-800 disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500">
                <ZoomIn className="w-4 h-4" />
              </button>
            </div>
          </div>
        </>
      )}
    </GenieWindow>
  );
}

// "Show chunks": every excerpt DocuMind searches, in order.
function ChunksViewer({ doc, sessionId, origin, onClosed }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    let alive = true;
    apiJson(`/session/${sessionId}/document/${doc.id}/chunks`).then(({ ok, data: d }) => {
      if (!alive) return;
      if (ok) setData(d); else setError(d.detail || 'Couldn’t load the chunks.');
    }).catch(() => alive && setError('Couldn’t load the chunks.'));
    return () => { alive = false; };
  }, [doc.id, sessionId]);
  const n = data ? data.chunks.length : 0;
  return (
    <GenieWindow origin={origin} onClosed={onClosed} labelledBy="chunks-title" width="min(980px, 94vw)" height="min(88vh, 1000px)">
      {(close) => (
        <>
          <ViewerTop id="chunks-title" title={doc.name} onClose={close} />
          <div className="flex-1 min-h-0 mx-3 rounded-xl bg-gray-200/80 dark:bg-black/50 overflow-y-auto">
            {error ? (
              <div className="h-full flex items-center justify-center p-8 text-sm text-gray-600 dark:text-gray-300">{error}</div>
            ) : !data ? (
              <div className="h-full flex items-center justify-center text-sm text-gray-500 dark:text-gray-400">Loading chunks…</div>
            ) : (
              <ol className="flex flex-col gap-4 p-5">
                {data.chunks.map((c, i) => (
                  <li key={c.index} className="min-h-[120px] bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-2xl px-6 py-5 shadow-sm">
                    <p className="text-xs font-semibold text-gray-500 dark:text-gray-400 mb-2">
                      Chunk {i + 1} of {n}{c.where ? ` · ${c.where}` : ''}
                    </p>
                    <p className="text-[15px] leading-7 text-gray-800 dark:text-gray-100 whitespace-pre-wrap break-words">{c.text}</p>
                  </li>
                ))}
              </ol>
            )}
          </div>
          <div className="h-11 shrink-0 flex items-center justify-center text-xs text-gray-600 dark:text-gray-300">
            {data ? `${n} ${n === 1 ? 'chunk' : 'chunks'}` : ''}
          </div>
        </>
      )}
    </GenieWindow>
  );
}

// ---------------------------------------------------------------- documents table

function formatSize(bytes) {
  if (!bytes) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

// 24-hour time, e.g. 17:43:22. Earlier days also show the date: 8 Dec 17:43:22.
function formatUploaded(seconds) {
  if (!seconds) return '—';
  const d = new Date(seconds * 1000);
  const time = d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
  if (d.toDateString() === new Date().toDateString()) return time;
  return `${d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })} ${time}`;
}

const NO_FILTERS = { types: [], size: 'any', chunks: 'any', uploaded: 'any' };
const SIZE_OPTIONS = [['any', 'Any size'], ['lt1', 'Under 1 MB'], ['1to5', '1 – 5 MB'], ['gt5', 'Over 5 MB']];
const CHUNK_OPTIONS = [['any', 'Any'], ['1to10', '1 – 10'], ['11to50', '11 – 50'], ['gt50', 'Over 50']];
const UPLOADED_OPTIONS = [['any', 'Any time'], ['15m', 'Last 15 minutes'], ['1h', 'Last hour'], ['today', 'Today'], ['before', 'Before today']];

function passesFilters(doc, f) {
  const mb = (doc.size || 0) / 1024 / 1024;
  if (f.types.length && !f.types.includes(fileExt(doc.name))) return false;
  if (f.size === 'lt1' && !(mb < 1)) return false;
  if (f.size === '1to5' && !(mb >= 1 && mb <= 5)) return false;
  if (f.size === 'gt5' && !(mb > 5)) return false;
  if (f.chunks === '1to10' && !(doc.chunks >= 1 && doc.chunks <= 10)) return false;
  if (f.chunks === '11to50' && !(doc.chunks >= 11 && doc.chunks <= 50)) return false;
  if (f.chunks === 'gt50' && !(doc.chunks > 50)) return false;
  const age = Date.now() / 1000 - (doc.uploadedAt || 0);
  const startOfToday = new Date().setHours(0, 0, 0, 0) / 1000;
  if (f.uploaded === '15m' && !(age <= 15 * 60)) return false;
  if (f.uploaded === '1h' && !(age <= 3600)) return false;
  if (f.uploaded === 'today' && !((doc.uploadedAt || 0) >= startOfToday)) return false;
  if (f.uploaded === 'before' && !((doc.uploadedAt || 0) < startOfToday)) return false;
  return true;
}
const activeFilterCount = (f) => (f.types.length ? 1 : 0) + ['size', 'chunks', 'uploaded'].filter(k => f[k] !== 'any').length;

function FilterGroup({ label, children }) {
  return (
    <fieldset className="mb-4">
      <legend className="text-xs font-semibold text-gray-500 dark:text-gray-400 mb-2">{label}</legend>
      <div className="flex flex-wrap gap-1.5">{children}</div>
    </fieldset>
  );
}
function FilterChip({ on, onClick, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={on}
      className={`px-2.5 py-1 rounded-full text-xs border transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
        on ? 'bg-blue-600 border-blue-600 text-white' : 'border-gray-200 dark:border-gray-700 text-gray-600 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-800'
      }`}
    >
      {children}
    </button>
  );
}

// Small panel that opens from the filter button. Choices only take effect on Apply.
function FilterPanel({ types, value, onApply, onClose }) {
  const [draft, setDraft] = useState(value);
  const ref = useRef(null);
  useEffect(() => {
    const onDown = (e) => { if (ref.current && !ref.current.contains(e.target) && !e.target.closest('[data-filter-button]')) onClose(); };
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); onClose(); } };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey, true);
    return () => { document.removeEventListener('mousedown', onDown); document.removeEventListener('keydown', onKey, true); };
  }, [onClose]);
  const toggleType = (t) => setDraft(d => ({ ...d, types: d.types.includes(t) ? d.types.filter(x => x !== t) : [...d.types, t] }));
  return (
    <div ref={ref} role="dialog" aria-label="Filter documents"
         className="absolute right-0 top-full mt-2 w-80 z-10 bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-700 rounded-xl shadow-xl p-4 origin-top-right filter-pop">
      <FilterGroup label="Type">
        {types.map(t => <FilterChip key={t} on={draft.types.includes(t)} onClick={() => toggleType(t)}>{t.toUpperCase()}</FilterChip>)}
      </FilterGroup>
      <FilterGroup label="Size">
        {SIZE_OPTIONS.map(([k, l]) => <FilterChip key={k} on={draft.size === k} onClick={() => setDraft(d => ({ ...d, size: k }))}>{l}</FilterChip>)}
      </FilterGroup>
      <FilterGroup label="Chunks">
        {CHUNK_OPTIONS.map(([k, l]) => <FilterChip key={k} on={draft.chunks === k} onClick={() => setDraft(d => ({ ...d, chunks: k }))}>{l}</FilterChip>)}
      </FilterGroup>
      <FilterGroup label="Uploaded">
        {UPLOADED_OPTIONS.map(([k, l]) => <FilterChip key={k} on={draft.uploaded === k} onClick={() => setDraft(d => ({ ...d, uploaded: k }))}>{l}</FilterChip>)}
      </FilterGroup>
      <div className="flex justify-end gap-2 pt-1">
        <button type="button" onClick={() => setDraft(NO_FILTERS)}
                className="px-3 py-1.5 text-sm font-medium text-gray-600 dark:text-gray-300 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-800 focus:outline-none">
          Reset
        </button>
        <button type="button" onClick={() => onApply(draft)}
                className="px-3 py-1.5 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400">
          Apply
        </button>
      </div>
    </div>
  );
}

// Every indexed document, newest first. Checked documents are the ones answers come from.
function DocumentsModal({ documents, selected, onToggle, onSetMany, onClose }) {
  const [filters, setFilters] = useState(NO_FILTERS);
  const [showFilter, setShowFilter] = useState(false);
  const newestFirst = useMemo(() => [...documents].sort((a, b) => (b.uploadedAt || 0) - (a.uploadedAt || 0)), [documents]);
  const types = useMemo(() => [...new Set(documents.map(d => fileExt(d.name)).filter(Boolean))].sort(), [documents]);
  const rows = newestFirst.filter(d => passesFilters(d, filters));
  const nFilters = activeFilterCount(filters);
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape' && !showFilter) onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showFilter, onClose]);
  const th = 'px-3 py-2.5 text-left text-xs font-semibold text-gray-500 dark:text-gray-400 whitespace-nowrap';
  const td = 'px-3 py-2.5 text-sm text-gray-600 dark:text-gray-300 whitespace-nowrap';
  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4 modal-fade" onMouseDown={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby="docs-title"
           className="w-full max-w-4xl max-h-[85vh] flex flex-col bg-white dark:bg-gray-900 rounded-2xl shadow-2xl border border-gray-200 dark:border-gray-800 modal-pop"
           onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between gap-4 px-6 pt-5 pb-4">
          <h3 id="docs-title" className="text-lg font-semibold text-gray-900 dark:text-gray-100">
            Total documents enabled for search: {selected.size}
          </h3>
          <div className="flex items-center gap-1">
            <div className="relative">
              <button
                type="button"
                data-filter-button
                onClick={() => setShowFilter(v => !v)}
                aria-expanded={showFilter}
                aria-label={nFilters ? `Filter documents (${nFilters} on)` : 'Filter documents'}
                title="Filter documents"
                className={`relative p-2 rounded-lg transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                  showFilter || nFilters ? 'text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/30' : 'text-gray-500 dark:text-gray-400 hover:bg-gray-100 dark:hover:bg-gray-800'
                }`}
              >
                <Filter className="w-[18px] h-[18px]" />
                {nFilters > 0 && (
                  <span className="absolute -top-1 -right-1 min-w-[16px] h-4 px-1 rounded-full bg-blue-600 text-white text-[10px] leading-4 text-center">{nFilters}</span>
                )}
              </button>
              {showFilter && (
                <FilterPanel
                  types={types}
                  value={filters}
                  onApply={(f) => { setFilters(f); setShowFilter(false); }}
                  onClose={() => setShowFilter(false)}
                />
              )}
            </div>
            <button type="button" onClick={onClose} aria-label="Close" className="p-2 rounded-lg text-gray-500 dark:text-gray-400 hover:bg-gray-100 dark:hover:bg-gray-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500">
              <X className="w-[18px] h-[18px]" />
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-auto mx-6 border border-gray-200 dark:border-gray-800 rounded-xl">
          <table className="w-full border-collapse">
            <thead className="sticky top-0 bg-gray-50 dark:bg-gray-800 z-[1]">
              <tr>
                <th className={`${th} w-10`}><span className="sr-only">Active</span></th>
                <th className={th}>Document name</th>
                <th className={th}>Type</th>
                <th className={`${th} text-right`}>Size</th>
                <th className={`${th} text-right`}>Chunks</th>
                <th className={th}>Uploaded</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(d => (
                <tr key={d.id} onClick={() => onToggle(d.id)}
                    className="border-t border-gray-100 dark:border-gray-800 hover:bg-gray-50 dark:hover:bg-gray-800/50 cursor-pointer">
                  <td className={`${td} w-10`}>
                    <input
                      type="checkbox"
                      checked={selected.has(d.id)}
                      onChange={() => onToggle(d.id)}
                      onClick={(e) => e.stopPropagation()}
                      aria-label={`Search ${d.name}`}
                      className="w-4 h-4 rounded border-gray-300 text-blue-600 focus:ring-blue-500 cursor-pointer"
                    />
                  </td>
                  <td className={`${td} max-w-[280px]`}>
                    <span className="flex items-center gap-2 min-w-0">
                      <DocIcon name={d.name} className="w-4 h-4 text-gray-400 shrink-0" />
                      <span className="truncate text-gray-900 dark:text-gray-100" title={d.name}>{d.name}</span>
                    </span>
                  </td>
                  <td className={td}>{fileExt(d.name).toUpperCase() || '—'}</td>
                  <td className={`${td} text-right tabular-nums`}>{formatSize(d.size)}</td>
                  <td className={`${td} text-right tabular-nums`}>{d.chunks}</td>
                  <td className={`${td} tabular-nums`}>{formatUploaded(d.uploadedAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && (
            <div className="py-10 text-center">
              <p className="text-sm text-gray-500 dark:text-gray-400">No documents match these filters.</p>
              <button type="button" onClick={() => setFilters(NO_FILTERS)} className="mt-2 text-sm font-medium text-blue-600 dark:text-blue-400 hover:underline focus:outline-none">Clear filters</button>
            </div>
          )}
        </div>

        <div className="flex items-center justify-between gap-4 px-6 py-4">
          <p className="text-xs text-gray-500 dark:text-gray-400">
            {nFilters ? `Showing ${rows.length} of ${documents.length}. ` : ''}Answers come only from checked documents.
          </p>
          <button type="button" onClick={onClose}
                  className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400">
            Done
          </button>
        </div>
      </div>
    </div>
  );
}


// ---------------------------------------------------------------- button labels

// Every element with a title shows it in a small rounded label after a short hover (sooner than the
// system's own tooltip, which is then turned off for that element). Works for all buttons at once.
const TIP_DELAY_MS = 250;
function TooltipLayer() {
  const [tip, setTip] = useState(null);     // { text, x, y, below }
  useEffect(() => {
    let timer = null;
    let current = null;
    const hide = () => { clearTimeout(timer); timer = null; current = null; setTip(null); };
    const show = (el) => {
      if (!el.isConnected) return;
      const text = el.getAttribute('data-tip');
      if (!text) return;
      const r = el.getBoundingClientRect();
      const below = r.bottom + 40 < window.innerHeight;
      setTip({ text, x: r.left + r.width / 2, y: below ? r.bottom + 6 : r.top - 6, below });
    };
    const over = (e) => {
      const el = e.target instanceof Element ? e.target.closest('[title], [data-tip]') : null;
      if (el === current) return;
      hide();
      if (!el) return;
      const t = el.getAttribute('title');
      if (t) { el.setAttribute('data-tip', t); el.removeAttribute('title'); }
      current = el;
      timer = setTimeout(() => show(el), TIP_DELAY_MS);
    };
    const out = (e) => { if (!e.relatedTarget) hide(); };
    document.addEventListener('mouseover', over);
    document.addEventListener('mouseout', out);
    document.addEventListener('mousedown', hide, true);
    document.addEventListener('keydown', hide, true);
    window.addEventListener('scroll', hide, true);
    window.addEventListener('blur', hide);
    return () => {
      clearTimeout(timer);
      document.removeEventListener('mouseover', over);
      document.removeEventListener('mouseout', out);
      document.removeEventListener('mousedown', hide, true);
      document.removeEventListener('keydown', hide, true);
      window.removeEventListener('scroll', hide, true);
      window.removeEventListener('blur', hide);
    };
  }, []);
  const boxRef = useRef(null);
  const [shift, setShift] = useState(0);
  useLayoutEffect(() => {
    const el = boxRef.current;
    if (!el || !tip) { setShift(0); return; }
    const r = el.getBoundingClientRect();
    const left = r.left - shift;          // where it would be without the current shift
    const right = r.right - shift;
    if (left < 6) setShift(6 - left);
    else if (right > window.innerWidth - 6) setShift(window.innerWidth - 6 - right);
    else setShift(0);
  }, [tip]);
  if (!tip) return null;
  return createPortal(
    <div
      ref={boxRef}
      role="tooltip"
      style={{
        position: 'fixed', left: tip.x + shift, top: tip.y, zIndex: 300, pointerEvents: 'none',
        transform: `translate(-50%, ${tip.below ? '0' : '-100%'})`,
      }}
    >
      <div className="ui-tip max-w-xs px-2.5 py-1 rounded-lg bg-gray-900 dark:bg-gray-700 text-white text-xs font-medium shadow-lg whitespace-pre-line"
           style={{ '--tip-from': tip.below ? '-3px' : '3px' }}>
        {tip.text}
      </div>
    </div>,
    document.body
  );
}

export default function App() {
  const [sessionId, setSessionId] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedDocs, setSelectedDocs] = useState(new Set());
  
  // Chats: each has its own messages; all of them use the same indexed documents.
  const [chats, setChats] = useState(() => [newChat()]);
  const [activeChatId, setActiveChatId] = useState(null);
  const activeChat = chats.find(c => c.id === activeChatId) || chats[chats.length - 1];
  const messages = activeChat.messages;
  const setChatMessages = (chatId, update) => setChats(prev => prev.map(c => (
    c.id === chatId ? { ...c, messages: typeof update === 'function' ? update(c.messages) : update } : c)));
  const setMessages = (update) => setChatMessages(activeChat.id, update);
  const [pendingChats, setPendingChats] = useState(() => new Set());   // chats waiting for an answer
  const isTyping = pendingChats.has(activeChat.id);
  const [chatToDelete, setChatToDelete] = useState(null);
  const [showSearch, setShowSearch] = useState(false);
  const [noMemory, setNoMemory] = useState(null);       // models chosen last time don't fit any more
  const [showDocsTable, setShowDocsTable] = useState(false);
  // Mac: the traffic lights hide in full screen, so the sidebar and search buttons move to the left edge.
  const [isFullscreen, setIsFullscreen] = useState(false);
  useEffect(() => {
    if (!isDesktop || !isMacOS) return undefined;
    let alive = true;
    let unlisten = null;
    let settle = null;
    (async () => {
      try {
        const { getCurrentWindow } = await import('@tauri-apps/api/window');
        const win = getCurrentWindow();
        // Entering full screen: macOS animates the window first, so the buttons slide over once the
        // window has settled (sliding during the system animation looks like a jump). Leaving: they
        // slide back right away, making room for the traffic lights as they return.
        const check = async (first) => {
          let f;
          try { f = await win.isFullscreen(); } catch { return; }
          if (!alive) return;
          clearTimeout(settle);
          if (f && !first) settle = setTimeout(() => alive && setIsFullscreen(true), 250);
          else setIsFullscreen(f);
        };
        await check(true);
        const stop = await win.onResized(() => check(false));
        if (alive) unlisten = stop; else stop();
      } catch { /* not running in the desktop app */ }
    })();
    return () => { alive = false; clearTimeout(settle); if (unlisten) unlisten(); };
  }, []);
  const roomForLights = isDesktop && isMacOS && !isFullscreen;
  const [renamingDoc, setRenamingDoc] = useState(null);
  const [docMenuFor, setDocMenuFor] = useState(null);
  const [viewing, setViewing] = useState(null);       // { kind: 'file' | 'chunks', doc, origin }
  const [aiReady, setAiReady] = useState(null);       // { ready, missing } while Settings is open
  const [settingsSaved, setSettingsSaved] = useState(null);   // the settings as saved, to see what changed
  const [highlightDoc, setHighlightDoc] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(() => {
    try { return localStorage.getItem('sidebarHidden') !== '1'; } catch { return true; }
  });
  const toggleSidebar = () => setSidebarOpen((o) => {
    try { localStorage.setItem('sidebarHidden', o ? '1' : '0'); } catch { /* storage unavailable */ }
    return !o;
  });
  // "Try asking": questions about the newest document, or DocuMind's own questions.
  const [suggest, setSuggest] = useState(null);       // { sessionId, docId, questions }
  const suggestReq = useRef(0);
  
  const [input, setInput] = useState('');
  // A click in the question box flashes its border blue for a moment: "you can type here".
  const [promptFlash, setPromptFlash] = useState(false);
  const flashTimer = useRef(null);
  const flashPrompt = () => {
    clearTimeout(flashTimer.current);
    setPromptFlash(true);
    flashTimer.current = setTimeout(() => setPromptFlash(false), 900);
  };
  useEffect(() => () => clearTimeout(flashTimer.current), []);
  
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadEta, setUploadEta] = useState('');
  
  
  const [editingMsgId, setEditingMsgId] = useState(null);
  const [editContent, setEditContent] = useState('');
  
  const [copiedId, setCopiedId] = useState(null);
  const [deleteConfirmId, setDeleteConfirmId] = useState(null);
  const [showSupportedFiles, setShowSupportedFiles] = useState(false);
  
  const [toast, setToast] = useState(null);
  const [limits, setLimits] = useState(DEFAULT_LIMITS);
  const [appStatus, setAppStatus] = useState(null);
  const [showSettings, setShowSettings] = useState(false);
  const [settingsForm, setSettingsForm] = useState(null);
  const [settingsTest, setSettingsTest] = useState(null);
  const [settingsBusy, setSettingsBusy] = useState(false);
  const [backendError, setBackendError] = useState(null);
  const [confirmDeleteAll, setConfirmDeleteAll] = useState(false);
  const [engineReady, setEngineReady] = useState(!isDesktop);
  const [showScrollFade, setShowScrollFade] = useState(false);
  const [update, setUpdate] = useState(null);           // a newer version, from the update check
  const [appVersion, setAppVersion] = useState('');
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [showUninstall, setShowUninstall] = useState(false);
  // Launch screen: shown, then "leaving" (fades out while the home screen eases in), then gone.
  const [launchGone, setLaunchGone] = useState(false);
  // "How to use" can be hidden to give the document list more room; the choice is remembered.
  const [howToHidden, setHowToHidden] = useState(() => {
    try { return localStorage.getItem('howToUseHidden') === '1'; } catch { return false; }
  });
  const toggleHowTo = () => setHowToHidden((h) => {
    try { localStorage.setItem('howToUseHidden', h ? '0' : '1'); } catch { /* storage unavailable */ }
    return !h;
  });
  useEffect(() => {
    if (!engineReady) return undefined;
    const t = setTimeout(() => setLaunchGone(true), 650);
    return () => clearTimeout(t);
  }, [engineReady]);

  const [isDarkMode, setIsDarkMode] = useState(() => {
    if (typeof window !== "undefined") {
      const savedTheme = localStorage.getItem('theme');
      if (savedTheme) return savedTheme === 'dark';
      return window.matchMedia('(prefers-color-scheme: dark)').matches;
    }
    return false;
  });

  useEffect(() => {
    try { if (activeChatId) localStorage.setItem('activeChat', activeChatId); } catch { /* storage unavailable */ }
  }, [activeChatId]);
  useEffect(() => {
    try { if (suggest && Array.isArray(suggest.questions)) localStorage.setItem('suggestedQuestions', JSON.stringify(suggest)); } catch { /* storage unavailable */ }
  }, [suggest]);

  // Cmd/Ctrl+K opens document search.
  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setShowSearch(true);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const messagesEndRef = useRef(null);
  const chatScrollRef = useRef(null);
  const followAnswer = useRef(true);   // keep the newest answer line in view unless the user scrolled up
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);
  const docListRef = useRef(null);

  useEffect(() => {
    const root = window.document.documentElement;
    if (isDarkMode) {
      root.classList.add('dark');
      localStorage.setItem('theme', 'dark');
    } else {
      root.classList.remove('dark');
      localStorage.setItem('theme', 'light');
    }
  }, [isDarkMode]);

  const toggleTheme = () => setIsDarkMode(prev => !prev);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  // New messages: scroll down. A new answer scrolls itself as its lines appear (followLine).
  const lastMsg = messages[messages.length - 1];
  useEffect(() => {
    followAnswer.current = true;
    if (lastMsg && (lastMsg.animate || lastMsg.live)) return;
    scrollToBottom();
  }, [messages.length, isTyping, activeChat.id]);
  const followLine = (el) => {
    const box = chatScrollRef.current;
    if (!box || !followAnswer.current) return;
    const over = el.getBoundingClientRect().bottom - box.getBoundingClientRect().bottom + 24;
    if (over > 0) box.scrollBy({ top: over, behavior: 'smooth' });
  };
  const onChatScroll = (e) => {
    const box = e.currentTarget;
    followAnswer.current = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
  };

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 150)}px`;
    }
  }, [input]);

  const checkScroll = () => {
    if (docListRef.current) {
      const { scrollTop, scrollHeight, clientHeight } = docListRef.current;
      const isAtBottom = Math.ceil(scrollTop + clientHeight) >= scrollHeight;
      setShowScrollFade(!isAtBottom && documents.length > 3);
    }
  };

  useEffect(() => {
    checkScroll();
    // Recheck when the list's height changes, e.g. when "How to use" is hidden or shown.
    const el = docListRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(() => checkScroll());
    ro.observe(el);
    return () => ro.disconnect();
  }, [documents]);

  useEffect(() => {
    if (!isUploading) {
      setUploadProgress(0);
      setUploadEta('');
    }
  }, [isUploading]);

  // On start: read limits and status, and (desktop) restore the last documents and chat.
  useEffect(() => {
    (async () => {
      try {
        await getBackend();          // desktop: waits until the local engine answers
        // Limits, status and the saved workspace are independent: ask for all three at once.
        const [lim, st, ws] = await Promise.all([apiJson('/limits'), apiJson('/status'), apiJson('/workspace')]);
        // A new download of DocuMind: the engine has erased all previous data; the window's own saved
        // state (theme, saved questions, layout) goes too, then the app starts once more, clean.
        if (st.ok && st.data.fresh_install) {
          try { localStorage.clear(); sessionStorage.clear(); } catch { /* storage unavailable */ }
          await apiJson('/install/fresh-done', { method: 'POST' }).catch(() => {});
          window.location.reload();
          return;
        }
        if (lim.ok) setLimits({ ...DEFAULT_LIMITS, ...lim.data });
        if (st.ok) setAppStatus(st.data);
        if (ws.ok && ws.data.session_id) {
          setSessionId(ws.data.session_id);
          const docs = (ws.data.documents || []).map(d => ({ id: d.doc_id, name: d.filename, chunks: d.chunks_count, size: d.size_bytes || 0, uploadedAt: d.created_at }));
          setDocuments(docs);
          setSelectedDocs(new Set(docs.map(d => d.id)));
          const restored = (ws.data.chats || []).map(c => ({
            id: c.chat_id, title: c.title, saved: true, pinned: !!c.pinned,
            messages: (c.messages || []).map(m => ({ id: `db-${m.id}`, role: m.role, content: m.content })),
          }));
          if (restored.length) {
            setChats(restored);
            let last = null;
            try { last = localStorage.getItem('activeChat'); } catch { /* storage unavailable */ }
            setActiveChatId(restored.some(c => c.id === last) ? last : restored[restored.length - 1].id);
          }
          try {
            const saved = JSON.parse(localStorage.getItem('suggestedQuestions') || 'null');
            if (saved && saved.sessionId === ws.data.session_id && Array.isArray(saved.questions)
                && (docs.some(d => d.id === saved.docId) || (saved.none && docs.length))) setSuggest(saved);
          } catch { /* storage unavailable */ }
        }
        setEngineReady(true);
        // Setup isn't optional: on every start, DocuMind first loads the models chosen last time (offline),
        // then checks the AI really works (Ollama running and an LLM, a vision model and an embedding
        // model loaded; online: a saved key). If not, Settings opens, every time, until it does. Settings
        // can't be closed before that, so quitting and reopening never skips the setup.
        if (isDesktop && st.ok) {
          (async () => {
            if (st.data.provider === 'ollama') {
              const chosen = await apiJson('/ollama/load-chosen', { method: 'POST' }).catch(() => ({ ok: false }));
              if (chosen.ok && chosen.data && chosen.data.not_enough_memory) setNoMemory(chosen.data.not_enough_memory);
            }
            const ready = await apiJson('/ai/ready').catch(() => ({ ok: false }));
            // a new download always starts in Settings: set up, or a check-up when models are already there
            if (ready.ok && ready.data && ready.data.ready && !st.data.first_run) return;
            const test = st.data.provider === 'ollama'
              ? await apiJson('/settings/test', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }).catch(() => ({ ok: false }))
              : { ok: false };
            openSettings(test.ok ? test.data : null);
          })();
        }
        // Look for a newer version a few seconds after start, so it never slows the launch.
        if (isDesktop) setTimeout(() => checkForUpdate().then(u => u && setUpdate(u)).catch(() => {}), 4000);
      } catch (err) {
        if (isDesktop) setBackendError(String(err?.message || err));
      }
    })();
  }, []);

  useEffect(() => {
    if (!isDesktop) return;
    import('@tauri-apps/api/app').then(({ getVersion }) => getVersion()).then(setAppVersion).catch(() => {});
  }, []);

  // Settings > "Check for updates"
  const checkUpdatesNow = async () => {
    setCheckingUpdate(true);
    try {
      const u = await checkForUpdate();
      if (u) { setUpdate(u); setShowSettings(false); }
      else setToast({ message: `You have the latest version of DocuMind${appVersion ? ` (${appVersion})` : ''}.`, type: 'success' });
    } catch {
      setToast({ message: "Couldn't check for updates. Check your internet connection and try again.", type: 'error' });
    } finally {
      setCheckingUpdate(false);
    }
  };

  // Opens Settings and checks the current AI straight away (offline: which models are downloaded).
  const openSettings = async (firstTest = null) => {
    setSettingsTest(firstTest);
    setConfirmDeleteAll(false);
    const { ok, data } = await apiJson('/settings');
    const form = ok ? { ...data, nvidia_api_key: '' } : settingsForm;
    if (ok) { setSettingsForm(form); setSettingsSaved(data); }
    setShowSettings(true);
    if (!firstTest && ok && (form.provider === 'ollama' || form.nvidia_key_set)) testSettings(form);
  };

  // Settings can be closed without saving only once the AI works: offline, Ollama is running with an LLM,
  // a model that reads images and an embedding model loaded; online, an NVIDIA key is saved.
  useEffect(() => {
    if (!showSettings || !isDesktop) return undefined;
    let alive = true;
    const check = () => apiJson('/ai/ready').then(({ ok, data }) => { if (alive && ok) setAiReady(data); }).catch(() => {});
    check();
    const t = setInterval(check, 2500);
    return () => { alive = false; clearInterval(t); };
  }, [showSettings]);
  // The LLM context window, the vision model context window and Thinking need Save (so a change is
  // deliberate), and take effect once saved. Model choices save themselves. Settings close directly
  // once the AI works and none of those three has unsaved changes.
  const differs = (k, dflt) => !!settingsForm && !!settingsSaved && String(settingsForm[k] ?? dflt) !== String(settingsSaved[k] ?? dflt);
  const local = !!settingsForm && settingsForm.provider === 'ollama';
  const unsaved = [
    local && differs('ollama_context', '32768') && 'LLM context window',
    local && differs('ollama_vision_context', '8192') && 'Vision model context window',
    local && (differs('thinking', 'auto') || differs('think_budget', '4096')) && 'Thinking',   // offline only
  ].filter(Boolean);
  const providerChanged = !!settingsForm && !!settingsSaved && settingsForm.provider !== settingsSaved.provider;
  const canSaveSettings = unsaved.length > 0 || providerChanged || !!(settingsForm && settingsForm.nvidia_api_key);
  const canCloseSettings = unsaved.length === 0 && (!isDesktop || !!(aiReady && aiReady.ready));
  const closeSettings = () => {
    if (!canCloseSettings) return;
    setShowSettings(false);
    if (isDesktop && appStatus?.first_run) {         // setup done: no more first-run Settings
      apiJson('/install/setup-done', { method: 'POST' }).catch(() => {});
      setAppStatus(s => (s ? { ...s, first_run: false } : s));
    }
  };
  // first use: the LLM and vision model aren't loaded yet, so Settings can't close
  const needModels = isDesktop && local && unsaved.length === 0 && !!aiReady && !aiReady.ready
    && (aiReady.missing || []).some(m => /LLM|vision/.test(m));
  const closeHint = unsaved.length
    ? `Save your changes first: ${unsaved.join(', ')}.`
    : needModels ? 'Load a LLM and Vision model first'
    : (aiReady && !aiReady.ready ? `To close, first: ${aiReady.missing.join(', ')}.` : 'Checking whether the AI is ready…');

  const settingsPayload = (form = settingsForm) => {
    const body = { ...form };
    ['nvidia_key_set', 'nvidia_key_hint', 'ram_gb', 'low_memory', 'recommended', 'defaults'].forEach(k => delete body[k]);
    if (!body.nvidia_api_key) delete body.nvidia_api_key; // empty field = keep the saved key
    body.nvidia_vision = 'on';      // online photo analysis is always on
    body.redact_secrets = 'on';     // secrets are always hidden from NVIDIA
    return body;
  };

  const testSettings = async (form = settingsForm) => {
    setSettingsBusy(true);
    const { data } = await apiJson('/settings/test', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settingsPayload(form)),
    });
    setSettingsTest(data);
    setSettingsBusy(false);
    return data;
  };

  const saveSettings = async () => {
    // Online AI: only switch once the key is known to work.
    if (settingsForm.provider === 'nvidia' && !(settingsTest && settingsTest.provider === 'nvidia' && settingsTest.ok)) {
      const result = await testSettings();
      if (!result || !result.ok) return;
    }
    const switched = appStatus && appStatus.provider !== settingsForm.provider;
    setSettingsBusy(true);
    const { ok, data } = await apiJson('/settings', {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settingsPayload()),
    });
    setSettingsBusy(false);
    if (ok) {
      setAppStatus(prev => ({ ...(prev || {}), provider: data.provider, nvidia_key_set: data.nvidia_key_set }));
      setSettingsSaved(data);
      setShowSettings(false);
      const which = data.provider === 'ollama' ? 'Now using offline AI on this computer.' : 'Now using online AI (NVIDIA).';
      const reindex = switched && documents.length ? ' Your documents are re-indexed for the new models when you ask your next question.' : '';
      showToast(`${which} No restart needed.${reindex}`, 'success');
    } else {
      showToast(`Could not save settings: ${data.detail || 'unknown error'}`, 'error');
    }
  };

  const deleteAllData = async () => {
    setSettingsBusy(true);
    const { ok, data } = await apiJson('/data', { method: 'DELETE' });
    setSettingsBusy(false);
    setConfirmDeleteAll(false);
    if (!ok) {
      showToast(data.detail || 'Could not delete your data.', 'error');
      return;
    }
    setSessionId(null);
    setDocuments([]);
    setSelectedDocs(new Set());
    setChats([newChat()]);
    setActiveChatId(null);
    setSuggest(null);
    setShowSettings(false);
    const st = await apiJson('/status');
    if (st.ok) setAppStatus(st.data);
    showToast('All DocuMind data was deleted from this computer.', 'success');
  };

  // Poll background indexing jobs until all are finished, updating the progress ring.
  const pollJobs = async (sid, jobIds) => {
    const params = new URLSearchParams({ session_id: sid });
    jobIds.forEach(id => params.append('job_ids', id));
    for (;;) {
      const { ok, data } = await apiJson(`/jobs?${params}`);
      if (ok) {
        const jobs = data.jobs || [];
        if (!jobs.length) return [];
        const pct = (jobs.reduce((sum, j) => sum + jobFraction(j), 0) / jobs.length) * 100;
        setUploadProgress(Math.min(99, pct));
        const active = jobs.find(j => j.status === 'running');
        setUploadEta(active ? `${active.label}${jobs.length > 1 ? ` · ${active.filename}` : ''}` : '');
        if (jobs.every(j => j.status !== 'running')) return jobs;
      }
      await new Promise(r => setTimeout(r, 500));
    }
  };

  const showToast = (message, type = 'success') => {
    setToast({ message, type });
  };

  const handleFileUpload = (e) => uploadFiles(Array.from(e.target.files));

  // Picked files, or files dropped in the browser (a dropped folder's files are named by their path in it).
  const uploadFiles = async (files) => {
    if (files.length === 0) return;
    const nameOf = (f) => f.relPath || f.name;

    const existingNames = new Set(documents.map(d => d.name));
    const duplicates = files.filter(f => existingNames.has(nameOf(f)));
    const uniqueFiles = files.filter(f => !existingNames.has(nameOf(f)));

    if (duplicates.length > 0) {
      showToast("File(s) already indexed!", 'error');
    }

    if (uniqueFiles.length === 0) {
      if (fileInputRef.current) fileInputRef.current.value = null;
      return;
    }

    // Check size limits before uploading, so users get an instant, specific message.
    // Skipped entirely when the backend reports limits are off (local setup).
    const resetPicker = () => { if (fileInputRef.current) fileInputRef.current.value = null; };
    const maxBytesFor = (f) => (IMAGE_EXT_RE.test(f.name) ? limits.max_image_mb : limits.max_file_mb) * MB;
    const tooBig = limits.enforced ? uniqueFiles.filter(f => f.size > maxBytesFor(f)) : [];
    const filesToUpload = limits.enforced ? uniqueFiles.filter(f => f.size <= maxBytesFor(f)) : uniqueFiles;

    if (tooBig.length > 0) {
      const names = tooBig.map(f => `${f.name} (${fmtMB(f.size)})`).join(', ');
      const limitText = limits.max_file_mb === limits.max_image_mb
        ? `${limits.max_file_mb} MB per file`
        : `${limits.max_file_mb} MB per file, ${limits.max_image_mb} MB per image`;
      showToast(`Too large: ${names}. The limit is ${limitText}.`, 'error');
    }
    if (limits.enforced && filesToUpload.length > limits.max_files) {
      showToast(`You selected ${filesToUpload.length} files. You can upload up to ${limits.max_files} at a time.`, 'error');
      resetPicker();
      return;
    }
    const totalBytes = filesToUpload.reduce((sum, f) => sum + f.size, 0);
    if (limits.enforced && totalBytes > limits.max_total_mb * MB) {
      showToast(`These files total ${fmtMB(totalBytes)}. The limit is ${limits.max_total_mb} MB per upload.`, 'error');
      resetPicker();
      return;
    }
    if (filesToUpload.length === 0) {
      resetPicker();
      return;
    }

    const formData = new FormData();
    filesToUpload.forEach(file => formData.append('files', file, nameOf(file)));
    if (sessionId) formData.append('session_id', sessionId);
    await sendUpload(() => apiJson('/upload', { method: 'POST', body: formData }));
  };

  // Files, ZIPs and folders dropped on the desktop app: the engine reads them from disk by path.
  const uploadPaths = (paths) => {
    if (!paths.length || isUploading) return;
    const zips = paths.filter(p => /\.zip$/i.test(p));
    if (zips.length > MAX_DROP_ZIPS) {
      showToast(`You dropped ${zips.length} ZIP files. Drop up to ${MAX_DROP_ZIPS} at a time.`, 'error');
      return;
    }
    return sendUpload(() => apiJson('/upload/paths', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paths, session_id: sessionId }),
    }));
  };

  const sendUpload = async (request) => {
    setIsUploading(true);
    try {
      const { ok, data } = await request();
      if (!ok) {
        if (data.detail && data.detail.includes("No readable text found in image(s)")) {
          showToast("Upload failed: failed to process file(s). No readable text found in image(s)", 'error');
        } else {
          showToast(`Upload failed: ${data.detail}`, 'error');
        }
        setIsUploading(false);
        return;
      }
      if (!sessionId) setSessionId(data.session_id);

      const failed = [...(data.failed || [])];
      const finished = await pollJobs(data.session_id, (data.jobs || []).map(j => j.job_id));
      const newDocs = finished
        .filter(j => j.status === 'done' && j.doc)
        .map(j => ({ id: j.doc.doc_id, name: j.doc.filename, chunks: j.doc.chunks_count, size: j.doc.size_bytes || 0, uploadedAt: j.doc.created_at || Date.now() / 1000 }));
      finished.filter(j => j.status === 'failed').forEach(j => failed.push({ filename: j.filename, error: j.error }));
      setUploadProgress(100);

      setDocuments(prev => [...prev, ...newDocs]);
      setSelectedDocs(prev => {
        const next = new Set(prev);
        newDocs.forEach(doc => next.add(doc.id));
        return next;
      });
      if (failed.length > 3) {
        // Many files from a ZIP: one message instead of one per file.
        const list = failed.slice(0, 8).map(f => `• ${f.filename}: ${f.error}`).join('\n');
        const more = failed.length > 8 ? `\n…and ${failed.length - 8} more.` : '';
        setMessages(prev => [...prev, {
          id: `msg-${Date.now()}-${Math.random()}`,
          role: 'assistant',
          content: `I couldn't analyze ${failed.length} files:\n${list}${more}`,
        }]);
      } else failed.forEach(f => {
        const ext = (String(f.filename).match(/\.([A-Za-z0-9]+)$/) || [, 'file'])[1].toLowerCase();
        setMessages(prev => [...prev, {
          id: `msg-${Date.now()}-${Math.random()}`,
          role: 'assistant',
          content: `I couldn't analyze "${f.filename}". ${f.error}`,
          report: { title: `Couldn't analyze a .${ext} file`, error: `Uploading a .${ext} file failed: ${f.error}` },
        }]);
      });
      // "Try asking" follows the last file of the upload; if that one couldn't be indexed (empty), none.
      const lastJob = finished[finished.length - 1];
      if (lastJob && lastJob.status === 'done' && lastJob.doc) {
        const last = newDocs.find(d => d.id === lastJob.doc.doc_id);
        if (last) suggestFor(data.session_id, last);
      } else if (lastJob) {
        suggestReq.current += 1;
        setSuggest({ sessionId: data.session_id, docId: null, none: true, questions: [] });
      }
      if (newDocs.length > 0) {
        const hidden = finished.reduce((n, j) => n + ((j.doc && j.doc.secrets_hidden) || 0), 0);
        const note = hidden ? ` ${hidden} password${hidden === 1 ? '' : 's'}, key${hidden === 1 ? '' : 's'} or card number${hidden === 1 ? '' : 's'} hidden from NVIDIA.` : '';
        const zips = data.archives || [];
        const skippedInZips = zips.reduce((n, z) => n + (z.skipped || 0), 0);
        const groupName = zips.every(z => z.filename.endsWith('/')) ? 'folders' : zips.some(z => z.filename.endsWith('/')) ? 'ZIPs and folders' : 'ZIPs';
        const zipNote = zips.length
          ? ` From ${zips.length === 1 ? zips[0].filename : `${zips.length} ${groupName}`}${skippedInZips ? `; ${skippedInZips} file${skippedInZips === 1 ? '' : 's'} skipped (hidden, unsupported or already indexed)` : ''}.`
          : '';
        showToast(`Successfully indexed ${newDocs.length} document(s).${zipNote}${note}`, 'success');
      } else if (failed.length > 0) {
        showToast(`Couldn't index ${failed.length === 1 ? `"${failed[0].filename}"` : `${failed.length} files`}.`, 'error');
      }
      setTimeout(() => setIsUploading(false), 400);
    } catch (err) {
      showToast("Error uploading files. Please try again.", 'error');
      setIsUploading(false);
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = null;
    }
  };

  // Ask the AI for 3 questions about a newly indexed document; keep the current ones if it fails.
  const suggestFor = async (sid, doc, picked = false) => {
    const req = ++suggestReq.current;
    // The previous questions fade out now; the new ones fade in when they're ready.
    setSuggest({ sessionId: sid, docId: doc.id, questions: null, picked });
    const form = new FormData();
    form.append('session_id', sid);
    form.append('doc_id', doc.id);
    try {
      const { ok, data } = await apiJson('/suggest', { method: 'POST', body: form });
      if (req !== suggestReq.current) return;
      setSuggest({ sessionId: sid, docId: doc.id, questions: ok && Array.isArray(data.questions) ? data.questions : [], picked });
    } catch {
      if (req === suggestReq.current) setSuggest({ sessionId: sid, docId: doc.id, questions: [], picked });
    }
  };

  // Clicking a document in the sidebar: its box gets a thin blue border and "Try asking" shows
  // 3 questions about it (until another document is clicked or new files are indexed).
  const pickedDoc = suggest && suggest.picked ? suggest.docId : null;
  const pickDoc = (doc, e) => {
    if (e && e.target.closest('input, button, a, [role="menu"], [role="menuitem"], textarea')) return;
    if (renamingDoc === doc.id || !sessionId) return;
    if (pickedDoc === doc.id && suggest && suggest.questions !== null && suggest.questions.length) return;
    suggestFor(sessionId, doc, true);
  };

  const triggerFilePicker = () => fileInputRef.current?.click();

  // Drag files, ZIPs or folders anywhere on the window: the app blurs and shows "Drop files here".
  const [dragging, setDragging] = useState(false);
  const dropRef = useRef({});
  dropRef.current = { uploadPaths, uploadFiles, isUploading };
  useEffect(() => {
    if (isDesktop) {
      // The desktop app gets the real paths, so folders and their sub-folders work too.
      let stop = null;
      let alive = true;
      (async () => {
        try {
          const { getCurrentWebview } = await import('@tauri-apps/api/webview');
          const un = await getCurrentWebview().onDragDropEvent(({ payload }) => {
            if (payload.type === 'enter' || payload.type === 'over') setDragging(!dropRef.current.isUploading);
            else if (payload.type === 'leave') setDragging(false);
            else if (payload.type === 'drop') {
              setDragging(false);
              if (!dropRef.current.isUploading) dropRef.current.uploadPaths(payload.paths || []);
            }
          });
          if (alive) stop = un; else un();
        } catch { /* not in the desktop app */ }
      })();
      return () => { alive = false; if (stop) stop(); };
    }
    // Browser: read dropped folders with the File System entries API.
    let depth = 0;
    const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
    const onEnter = (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth += 1; setDragging(!dropRef.current.isUploading); };
    const onOver = (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = dropRef.current.isUploading ? 'none' : 'copy'; };
    const onLeave = (e) => { if (!hasFiles(e)) return; depth = Math.max(0, depth - 1); if (depth === 0) setDragging(false); };
    const onDrop = async (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      setDragging(false);
      if (dropRef.current.isUploading) return;
      const entries = Array.from(e.dataTransfer.items || []).map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
      const files = entries.length ? await filesFromEntries(entries) : Array.from(e.dataTransfer.files || []);
      if (files.error) { showToast(files.error, 'error'); return; }
      dropRef.current.uploadFiles(files);
    };
    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onEnter);
      window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, []);

  // "View file" / "Show chunks" open out of the file's card (the genie effect needs where it is).
  const openViewer = (kind, doc) => {
    const card = document.getElementById(`doc-${doc.id}`);
    const r = sidebarOpen && card ? card.getBoundingClientRect() : null;
    setViewing({ kind, doc, origin: r ? { left: r.left, top: r.top, width: r.width, height: r.height } : null });
  };

  const renameDocument = async (doc, name) => {
    if (!sessionId || name === doc.name) return;
    setDocuments(prev => prev.map(d => (d.id === doc.id ? { ...d, name } : d)));
    const { ok, data } = await apiJson(`/session/${sessionId}/document/${doc.id}`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }),
    });
    if (ok) setDocuments(prev => prev.map(d => (d.id === doc.id ? { ...d, name: data.filename } : d)));
    else {
      setDocuments(prev => prev.map(d => (d.id === doc.id ? { ...d, name: doc.name } : d)));
      showToast(`Couldn't rename the file: ${data.detail || 'unknown error'}`, 'error');
    }
  };

  // Search result picked: show the sidebar, scroll to the document and highlight it briefly.
  const revealDoc = (doc) => {
    setShowSearch(false);
    const wasOpen = sidebarOpen;
    if (!wasOpen) toggleSidebar();
    setTimeout(() => {
      document.getElementById(`doc-${doc.id}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      setHighlightDoc(doc.id);
      setTimeout(() => setHighlightDoc(h => (h === doc.id ? null : h)), 1800);
    }, wasOpen ? 0 : 320);
  };

  const toggleDoc = (docId) => {
    setSelectedDocs(prev => {
      const next = new Set(prev);
      if (next.has(docId)) next.delete(docId);
      else next.add(docId);
      return next;
    });
  };

  const selectAll = () => setSelectedDocs(new Set(documents.map(d => d.id)));
  const selectNone = () => setSelectedDocs(new Set());

  const confirmDeleteDoc = async () => {
    if (!sessionId || !deleteConfirmId) return;
    try {
      await api(`/session/${sessionId}/document/${deleteConfirmId}`, { method: 'DELETE' });
      setDocuments(prev => prev.filter(d => d.id !== deleteConfirmId));
      setSelectedDocs(prev => {
        const next = new Set(prev);
        next.delete(deleteConfirmId);
        return next;
      });
    } catch (err) {
      showToast("Failed to delete document.", 'error');
    } finally {
      setDeleteConfirmId(null);
    }
  };

  const executeQuery = async (text, msgId) => {
    const chatId = activeChat.id;
    setPendingChats(prev => new Set(prev).add(chatId));

    // Every chat gets a session id, so its history can be saved and restored (desktop app).
    let sid = sessionId;
    if (!sid) {
      sid = newSessionId();
      setSessionId(sid);
    }
    const formData = new FormData();
    formData.append('session_id', sid);
    formData.append('question', text);
    formData.append('chat_id', chatId);
    if (activeChat.customTitle && !activeChat.saved && activeChat.title) formData.append('chat_title', activeChat.title);
    selectedDocs.forEach(id => formData.append('doc_ids', id));

    const answerId = `answer-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;   // never the question's id
    const setAnswer = (fields) => setChats(prev => prev.map(c => {
      if (c.id !== chatId) return c;
      const exists = c.messages.some(m => m.id === answerId);
      if (!exists && fields.content === undefined) return c;   // nothing arrived yet: nothing to update
      const messages = exists
        ? c.messages.map(m => (m.id === answerId ? { ...m, ...fields } : m))
        : [...c.messages, { id: answerId, role: 'assistant', content: '', ...fields }];
      return { ...c, messages };
    }));
    try {
      // The answer streams in as the AI writes it (one JSON object per line).
      const res = await api('/query/stream', { method: 'POST', body: formData });
      if (!res.ok || !res.body) {
        let detail = 'unknown error';
        try { detail = (await res.json()).detail || detail; } catch { /* not JSON */ }
        showToast(`Query failed: ${detail}`, 'error');
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let streamed = false;
      let finished = false;
      let thinkingSince = 0;
      let readParts = 0;
      const thoughtFor = () => (thinkingSince ? Math.max(1, Math.round((Date.now() - thinkingSince) / 1000)) : undefined);
      const handle = (ev) => {
        if (ev.type === 'progress') {
          // Whole-document analysis: reading every part of a long document before answering.
          if (!thinkingSince) thinkingSince = Date.now();
          if (ev.read) readParts = ev.read;
          else if (ev.total) readParts = ev.total;
          setAnswer({ content: '', thinking: true, thinkingSince, progress: { label: ev.label, done: ev.done || 0, total: ev.total || 0 }, readParts });
        } else if (ev.type === 'thinking') {
          if (!thinkingSince) thinkingSince = Date.now();
          setAnswer({ content: '', thinking: true, thinkingSince, progress: null, readParts });
        } else if (ev.type === 'partial') {
          if (!streamed && thinkingSince) setAnswer({ thinking: false, thoughtFor: thoughtFor() });
          streamed = true;
          setAnswer({ content: ev.answer, live: true });
        } else if (ev.type === 'done') {
          finished = true;
          setChats(prev => prev.map(c => {
            if (c.id !== chatId) return c;
            if (c.pinned && !c.saved) savePin(sid, chatId, true);
            return { ...c, saved: true, title: c.title || chatTitle(text) };
          }));
          if (!streamed && thinkingSince) setAnswer({ thinking: false, thoughtFor: thoughtFor() });
          if (streamed) {
            // Keep the fade going for the last words, then show the answer plainly.
            setAnswer({ content: ev.answer, live: true });
            setTimeout(() => setAnswer({ live: false }), WORD_FADE_MS + 200);
          } else {
            // Arrived in one go (questions about photos): show it word by word.
            setAnswer({ content: ev.answer, animate: true });
            const words = countWords(ev.answer);
            setTimeout(() => setAnswer({ animate: false }), words * wordStep(words) + 600);
          }
        } else if (ev.type === 'error') {
          finished = true;
          if (streamed) setAnswer({ live: false });
          if (thinkingSince && !streamed) setChats(prev => prev.map(c => (c.id !== chatId ? c
            : { ...c, messages: c.messages.filter(m => !(m.id === answerId && !m.content)) })));
          showToast(`Query failed: ${ev.detail}`, 'error');
        }
      };
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf('\n')) >= 0) {
          const lineText = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (lineText) { try { handle(JSON.parse(lineText)); } catch { /* ignore a broken line */ } }
        }
      }
      if (buffer.trim()) { try { handle(JSON.parse(buffer)); } catch { /* ignore */ } }
      if (!finished) {
        if (streamed) setAnswer({ live: false });
        showToast('The answer stopped before it finished. Try asking again.', 'error');
      }
    } catch (err) {
      setAnswer({ live: false });
      showToast("Error getting answer.", 'error');
    } finally {
      setPendingChats(prev => { const next = new Set(prev); next.delete(chatId); return next; });
    }
  };

  const handleSendMessage = (text) => {
    if (!text.trim()) return;

    const msgId = `msg-${Date.now()}`;
    const userMsg = { 
      id: msgId,
      role: 'user', 
      content: text
    };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    
    executeQuery(text, msgId);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage(input);
    }
  };

  const handleCopy = (id, text) => {
    const plainText = text.replace(/<[^>]+>/g, '');
    navigator.clipboard.writeText(plainText);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const startEditing = (id, content) => {
    setEditingMsgId(id);
    setEditContent(content);
  };

  const saveEdit = (id) => {
    if (!editContent.trim()) return;
    setMessages(prev => 
      prev.map(msg => msg.id === id ? { ...msg, content: editContent } : msg)
    );
    setEditingMsgId(null);
    setEditContent('');
    executeQuery(editContent, id);
  };

  const cancelEdit = () => {
    setEditingMsgId(null);
    setEditContent('');
  };

  // "+": open an empty chat (reuse one that is still empty).
  // "+": open a new chat, unless one is still unused (no conversation yet): then go to that one.
  const startNewChat = () => {
    const unused = chats.find(c => c.messages.length === 0 && !pendingChats.has(c.id));
    if (unused) setActiveChatId(unused.id);
    else {
      const c = newChat();
      setChats(prev => [...prev, c]);
      setActiveChatId(c.id);
    }
    setInput('');
    setTimeout(() => textareaRef.current?.focus(), 0);
  };

  const renameChat = async (chatId, title) => {
    const chat = chats.find(c => c.id === chatId);
    if (!chat) return;
    setChats(prev => prev.map(c => (c.id === chatId ? { ...c, title, customTitle: true } : c)));
    if (chat.saved && sessionId) {
      const { ok, data } = await apiJson(`/session/${sessionId}/chat/${chatId}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: title }),
      });
      if (!ok) {
        setChats(prev => prev.map(c => (c.id === chatId ? { ...c, title: chat.title } : c)));
        showToast(`Couldn't rename the chat: ${data.detail || 'unknown error'}`, 'error');
      }
    }
  };

  // Pinned chats stay at the front of the tabs, with a pin at their left.
  const savePin = (sid, chatId, pinned) => apiJson(`/session/${sid}/chat/${chatId}/pin`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pinned }),
  });
  const pinChat = async (chatId, pinned) => {
    const chat = chats.find(c => c.id === chatId);
    if (!chat) return;
    setChats(prev => prev.map(c => (c.id === chatId ? { ...c, pinned } : c)));
    if (chat.saved && sessionId) {
      const { ok } = await savePin(sessionId, chatId, pinned).catch(() => ({ ok: false }));
      if (!ok) {
        setChats(prev => prev.map(c => (c.id === chatId ? { ...c, pinned: chat.pinned } : c)));
        showToast(`Couldn't ${pinned ? 'pin' : 'unpin'} the chat. Please try again.`, 'error');
      }
    }
  };

  // Close button on a tab, or the bin: an empty chat closes at once, otherwise confirm first.
  const requestDeleteChat = (chatId) => {
    const chat = chats.find(c => c.id === chatId);
    if (!chat) return;
    if (chat.messages.length === 0 && !pendingChats.has(chatId)) deleteChat(chatId);
    else setChatToDelete(chatId);
  };
  const deleteChat = (chatId) => {
    const chat = chats.find(c => c.id === chatId);
    if (chat && chat.saved && sessionId) api(`/session/${sessionId}/chat/${chatId}`, { method: 'DELETE' }).catch(() => {});
    const idx = chats.findIndex(c => c.id === chatId);
    const rest = chats.filter(c => c.id !== chatId);
    if (rest.length === 0) {
      const c = newChat();
      setChats([c]);
      setActiveChatId(c.id);
    } else {
      setChats(rest);
      if (chatId === activeChat.id) setActiveChatId(rest[Math.max(0, idx - 1)].id);
    }
    setChatToDelete(null);
  };

  // "Try asking": questions about the newest document while it is indexed, otherwise DocuMind's own.
  // No documents: DocuMind's own questions. Otherwise only questions about the newest document (none
  // for an empty or non-English one). null = still being written: the old ones fade out meanwhile.
  const forNewest = !!suggest && (documents.some(d => d.id === suggest.docId) || (suggest.none && documents.length > 0));
  const questionsLoading = forNewest && suggest.questions === null;
  const targetQuestions = forNewest ? (suggest.questions || []) : DEFAULT_QUESTIONS;
  const targetKey = targetQuestions.join('\n');
  const [shownQuestions, setShownQuestions] = useState(DEFAULT_QUESTIONS);
  const [questionsFading, setQuestionsFading] = useState(false);
  useEffect(() => {
    if (shownQuestions.join('\n') === targetKey) { setQuestionsFading(false); return undefined; }
    let raf1 = 0;
    let raf2 = 0;
    setQuestionsFading(true);                                  // fade the current ones out...
    const t = setTimeout(() => {
      setShownQuestions(targetQuestions);                      // ...swap while invisible...
      raf1 = requestAnimationFrame(() => { raf2 = requestAnimationFrame(() => setQuestionsFading(false)); });   // ...fade in
    }, shownQuestions.length ? 280 : 0);
    return () => { clearTimeout(t); cancelAnimationFrame(raf1); cancelAnimationFrame(raf2); };
  }, [targetKey]);
  const suggestedQuestions = shownQuestions;
  // The row opens and closes smoothly (no jump) when questions appear or go away.
  const questionsRowOpen = shownQuestions.length > 0 || questionsLoading || (targetQuestions.length > 0);

  const radius = 20;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (uploadProgress / 100) * circumference;

  return (
    <div className="flex flex-col h-screen w-full font-sans overflow-hidden bg-gray-50 dark:bg-gray-950 transition-colors duration-200">
      
      {toast && <Toast message={toast.message} type={toast.type} onClose={() => setToast(null)} />}

      {update && engineReady && !backendError && <UpdatePrompt update={update} onLater={() => setUpdate(null)} />}
      {showUninstall && <UninstallFlow onClose={() => setShowUninstall(false)} />}

      {deleteConfirmId && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4">
          <div className="bg-white dark:bg-gray-800 rounded-2xl p-6 max-w-sm w-full shadow-2xl border border-gray-200 dark:border-gray-700">
            <div className="flex items-center gap-3 mb-4 text-red-600 dark:text-red-400">
              <AlertTriangle className="w-6 h-6" />
              <h3 className="text-lg font-semibold">Delete Document?</h3>
            </div>
            <p className="text-sm text-gray-600 dark:text-gray-300 mb-6">
              Are you sure you want to remove this document from the index? This action cannot be undone.
            </p>
            <div className="flex justify-end gap-3">
              <button 
                onClick={() => setDeleteConfirmId(null)}
                className="px-4 py-2 text-sm font-medium text-gray-700 dark:text-gray-300 bg-gray-100 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 transition-colors focus:outline-none"
              >
                Cancel
              </button>
              <button 
                onClick={confirmDeleteDoc}
                className="px-4 py-2 text-sm font-medium text-white bg-red-600 rounded-lg hover:bg-red-700 transition-colors focus:outline-none"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}

      {chatToDelete && (() => {
        const chat = chats.find(c => c.id === chatToDelete);
        return (
          <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4 modal-fade">
            <div role="alertdialog" aria-modal="true" aria-labelledby="delete-chat-title" className="bg-white dark:bg-gray-800 rounded-2xl p-6 max-w-sm w-full shadow-2xl border border-gray-200 dark:border-gray-700 modal-pop">
              <div className="flex items-center gap-3 mb-4 text-red-600 dark:text-red-400">
                <AlertTriangle className="w-6 h-6" />
                <h3 id="delete-chat-title" className="text-lg font-semibold">Delete this chat?</h3>
              </div>
              <p className="text-sm text-gray-600 dark:text-gray-300 mb-6">
                {chat && chat.title ? <>“{chat.title}” and its messages will be deleted.</> : 'This chat and its messages will be deleted.'} Your documents stay indexed.
              </p>
              <div className="flex justify-end gap-3">
                <button
                  onClick={() => setChatToDelete(null)}
                  className="px-4 py-2 text-sm font-medium text-gray-700 dark:text-gray-300 bg-gray-100 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 transition-colors focus:outline-none"
                >
                  Cancel
                </button>
                <button
                  autoFocus
                  onClick={() => deleteChat(chatToDelete)}
                  className="px-4 py-2 text-sm font-medium text-white bg-red-600 rounded-lg hover:bg-red-700 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-red-400"
                >
                  Delete
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      <TooltipLayer />
      {noMemory && <NotEnoughMemoryModal info={noMemory} onClose={() => setNoMemory(null)} />}

      {viewing && viewing.kind === 'file' && (
        <FileViewer key={viewing.doc.id} doc={viewing.doc} sessionId={sessionId} origin={viewing.origin} onClosed={() => setViewing(null)} />
      )}
      {viewing && viewing.kind === 'chunks' && (
        <ChunksViewer key={viewing.doc.id} doc={viewing.doc} sessionId={sessionId} origin={viewing.origin} onClosed={() => setViewing(null)} />
      )}

      {showDocsTable && (
        <DocumentsModal
          documents={documents}
          selected={selectedDocs}
          onToggle={toggleDoc}
          onSetMany={(ids, on) => setSelectedDocs(prev => {
            const next = new Set(prev);
            ids.forEach(id => (on ? next.add(id) : next.delete(id)));
            return next;
          })}
          onClose={() => setShowDocsTable(false)}
        />
      )}

      {showSearch && (
        <DocSearch
          documents={documents}
          onClose={() => setShowSearch(false)}
          onPick={revealDoc}
          onUpload={() => { setShowSearch(false); triggerFilePicker(); }}
        />
      )}

      {!launchGone && !backendError && (
        <div data-tauri-drag-region role="status" aria-label="Starting DocuMind" aria-hidden={engineReady || undefined}
             className={`launch-screen fixed inset-0 z-[120] flex items-center justify-center bg-gray-50 dark:bg-gray-950 ${engineReady ? 'is-leaving' : ''}`}>
          <div className="launch-mark flex flex-col items-center">
            <Logo className="w-20 h-20 drop-shadow-xl" />
          </div>
        </div>
      )}

      {backendError && (
        <div className="fixed inset-0 z-[110] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4">
          <div className="bg-white dark:bg-gray-800 rounded-2xl p-6 max-w-md w-full shadow-2xl border border-gray-200 dark:border-gray-700">
            <div className="flex items-center gap-3 mb-4">
              <Logo className="w-10 h-10 shrink-0" />
              <h3 className="text-lg font-semibold text-red-600 dark:text-red-400">DocuMind couldn't start</h3>
            </div>
            <p className="text-sm text-gray-600 dark:text-gray-300 mb-4">{String(backendError).split('\n\nDetails:\n')[0]} Please restart DocuMind.</p>
            {String(backendError).includes('\n\nDetails:\n') && (
              <pre className="text-xs text-gray-700 dark:text-gray-300 bg-gray-100 dark:bg-gray-900 rounded-lg p-3 max-h-48 overflow-auto whitespace-pre-wrap break-words select-text">
                {String(backendError).split('\n\nDetails:\n')[1]}
              </pre>
            )}
            <div className="mt-4 flex items-center justify-between gap-3">
              <span className="text-xs text-gray-500 dark:text-gray-400">Still happens after restarting?</span>
              <button type="button"
                      onClick={() => reportProblem({ title: "DocuMind couldn't start", error: String(backendError).replace('\n\nDetails:\n', '\n') })}
                      className="px-3 py-1.5 text-sm font-medium text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/20 rounded-lg hover:bg-blue-100 focus:outline-none">
                Report this problem
              </button>
            </div>
          </div>
        </div>
      )}

      {showSettings && settingsForm && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4">
          <div className="bg-white dark:bg-gray-800 rounded-2xl p-6 max-w-3xl w-full shadow-2xl border border-gray-200 dark:border-gray-700 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center gap-3 mb-4">
              <Settings className="w-6 h-6 text-blue-600 dark:text-blue-400" />
              <h3 className="text-lg font-semibold text-blue-600 dark:text-blue-400">Settings</h3>
              {needModels && <span className="ml-auto text-xs text-gray-500 dark:text-gray-400" id="close-settings-label">Load a LLM and Vision model first</span>}
              <button
                type="button"
                onClick={closeSettings}
                disabled={!canCloseSettings}
                aria-label="Close settings"
                aria-describedby={needModels ? 'close-settings-label' : undefined}
                title={canCloseSettings ? 'Close settings' : closeHint}
                className={`${needModels ? '' : 'ml-auto '}p-1.5 rounded-lg text-gray-500 dark:text-gray-400 hover:bg-gray-100 dark:hover:bg-gray-700 hover:text-gray-800 dark:hover:text-gray-100 disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500`}
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <p className="text-xs text-gray-500 dark:text-gray-400 mb-4">
              {settingsForm.provider === 'nvidia'
                ? 'With online AI, your document text, questions and images are sent to NVIDIA.'
                : 'Your documents, chats and settings are stored only on this computer.'}
            </p>

            <div className="grid grid-cols-2 gap-3 mb-5">
              {[
                { id: 'ollama', icon: Lock, title: 'Offline & private', badge: 'Default', text: 'Runs on this computer with Ollama. Nothing you upload or ask leaves it.' },
                { id: 'nvidia', icon: Cloud, title: 'Online (NVIDIA)', text: 'Faster on older computers, stronger answers. Needs internet and a free API key.' },
              ].map(opt => (
                <button
                  key={opt.id}
                  onClick={() => {
                    if (settingsForm.provider === opt.id) return;
                    const next = { ...settingsForm, provider: opt.id };
                    setSettingsForm(next);
                    setSettingsTest(null);
                    if (opt.id === 'ollama' || next.nvidia_key_set) testSettings(next);
                  }}
                  className={`text-left p-3 rounded-xl border-2 transition-colors focus:outline-none ${settingsForm.provider === opt.id ? 'border-blue-500 bg-blue-50 dark:bg-blue-900/20' : 'border-gray-200 dark:border-gray-700 hover:border-gray-300'}`}
                >
                  <div className="flex items-center gap-2 font-medium text-sm text-gray-900 dark:text-gray-100">
                    <opt.icon className="w-4 h-4" />{opt.title}
                    {opt.badge && <span className="ml-auto text-[10px] font-semibold uppercase tracking-wide text-green-700 dark:text-green-400 bg-green-50 dark:bg-green-900/30 rounded px-1.5 py-0.5">{opt.badge}</span>}
                  </div>
                  <p className="text-xs text-gray-500 dark:text-gray-400 mt-1">{opt.text}</p>
                </button>
              ))}
            </div>

            {settingsForm.provider === 'nvidia' ? (
              <NvidiaSettings form={settingsForm} setForm={setSettingsForm} test={settingsTest} busy={settingsBusy} onTest={() => testSettings()} />
            ) : (
              <>
                <OllamaSetup test={settingsTest} busy={settingsBusy} onCheck={() => testSettings()}
                             chosen={[...new Set([settingsForm.ollama_chat_model,
                               settingsForm.ollama_vision_model === 'same' ? (seesImages(settingsForm.ollama_chat_model) ? settingsForm.ollama_chat_model : 'qwen3-vl:4b-thinking') : settingsForm.ollama_vision_model,
                               settingsForm.ollama_embed_model || 'embeddinggemma:300m'])].filter(m => m && m !== 'off')} />
                <OllamaSettings form={settingsForm} setForm={setSettingsForm}
                                onSaved={(data) => {
                                  setAppStatus(prev => ({ ...(prev || {}), provider: data.provider, nvidia_key_set: data.nvidia_key_set }));
                                  setSettingsSaved(data);
                                }} />
              </>
            )}

            {appStatus && !appStatus.ocr && (
              <p className="text-xs text-amber-700 dark:text-amber-400 bg-amber-50 dark:bg-amber-900/20 rounded-lg p-2 mb-4">
                Tesseract OCR isn't installed, so scanned PDFs and text in images can't be read. Mac: <code>brew install tesseract</code>, then restart DocuMind.
              </p>
            )}

            <div className="flex justify-between gap-3">
              <span />
              <div className="flex gap-3">
                {!needModels && (
                  <button onClick={closeSettings} disabled={!canCloseSettings} title={canCloseSettings ? undefined : closeHint}
                          className="px-4 py-2 text-sm font-medium text-gray-700 dark:text-gray-300 bg-gray-100 dark:bg-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-600 disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none">
                    Cancel
                  </button>
                )}
                <button onClick={saveSettings}
                        title={canSaveSettings ? undefined : 'Nothing to save: model choices save themselves.'}
                        disabled={settingsBusy || !canSaveSettings || (settingsForm.provider === 'nvidia' && !settingsForm.nvidia_key_set && !settingsForm.nvidia_api_key)}
                        className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50 focus:outline-none">
                  {settingsForm.provider === 'nvidia' ? 'Save and use online AI' : 'Save'}
                </button>
              </div>
            </div>

            <div className="mt-8 space-y-5">
              <section>
                <h4 className="text-xs font-semibold text-gray-500 dark:text-gray-400 mb-2">About</h4>
                <div className="rounded-xl border border-gray-200 dark:border-gray-700 divide-y divide-gray-200 dark:divide-gray-700">
                  {isDesktop && (
                    <SettingsRow title={`DocuMind ${appVersion}`} text="Updates install inside the app.">
                      <button type="button" onClick={checkUpdatesNow} disabled={checkingUpdate} className={ROW_BTN}>
                        <RefreshCw className={`w-3.5 h-3.5 ${checkingUpdate ? 'animate-spin' : ''}`} />
                        {checkingUpdate ? 'Checking…' : 'Check for updates'}
                      </button>
                    </SettingsRow>
                  )}
                  <SettingsRow title="Help improve DocuMind" text="Share an idea, or tell us what went wrong.">
                    <button type="button" onClick={() => openLink(FEEDBACK_URL)} className={ROW_BTN}>
                      Send feedback <ExternalLink className="w-3.5 h-3.5" />
                    </button>
                    <button type="button" onClick={() => reportProblem({ title: '' })} className={ROW_BTN}>
                      Report a problem <ExternalLink className="w-3.5 h-3.5" />
                    </button>
                  </SettingsRow>
                </div>
              </section>

              <section>
                <h4 className="text-xs font-semibold text-gray-500 dark:text-gray-400 mb-2">Your data</h4>
                <div className="rounded-xl border border-gray-200 dark:border-gray-700 divide-y divide-gray-200 dark:divide-gray-700">
                  <SettingsRow title="Delete all my data" text="Removes every document, chat and setting DocuMind stored on this computer.">
                    {!confirmDeleteAll && (
                      <button type="button" onClick={() => setConfirmDeleteAll(true)} className={ROW_BTN_DANGER}>Delete</button>
                    )}
                  </SettingsRow>
                  {confirmDeleteAll && (
                    <div className="px-4 py-3 bg-red-50 dark:bg-red-900/20" role="alert">
                      <p className="text-sm text-red-800 dark:text-red-300 mb-3">
                        This permanently deletes every document, chat and setting DocuMind has stored on this computer,
                        including your NVIDIA API key. Your original files elsewhere on your computer are not touched.
                      </p>
                      <div className="flex justify-end gap-3">
                        <button onClick={() => setConfirmDeleteAll(false)} className="px-3 py-1.5 text-sm font-medium text-gray-700 dark:text-gray-300 bg-white dark:bg-gray-700 rounded-lg border border-gray-200 dark:border-gray-600 focus:outline-none">
                          Cancel
                        </button>
                        <button onClick={deleteAllData} disabled={settingsBusy} className="px-3 py-1.5 text-sm font-medium text-white bg-red-600 rounded-lg hover:bg-red-700 disabled:opacity-50 focus:outline-none">
                          Delete everything
                        </button>
                      </div>
                    </div>
                  )}
                  {isDesktop && (
                    <SettingsRow title="Uninstall DocuMind" text="Removes the app and its data. You choose which models to keep.">
                      <button type="button" onClick={() => setShowUninstall(true)} className={ROW_BTN_DANGER}>Uninstall</button>
                    </SettingsRow>
                  )}
                </div>
              </section>
            </div>
          </div>
        </div>
      )}

      {showSupportedFiles && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/50 backdrop-blur-sm px-4">
          <div className="bg-white dark:bg-gray-800 rounded-2xl p-6 max-w-md w-full shadow-2xl border border-gray-200 dark:border-gray-700">
            <div className="flex items-center gap-3 mb-4 text-blue-600 dark:text-blue-400">
              <Info className="w-6 h-6" />
              <h3 className="text-lg font-semibold">Supported File Types</h3>
            </div>
            <p className="text-sm text-gray-600 dark:text-gray-300 mb-4">
              DocuMind can extract text from the following file formats:
            </p>
            <ul className="list-disc pl-5 text-sm text-gray-600 dark:text-gray-300 space-y-2 mb-6">
              <li>Documents: PDF, DOCX, TXT, MD, HTML</li>
              <li>Spreadsheets: XLSX, CSV, TSV</li>
              <li>Presentations: PPTX</li>
              <li>Code: PY, JS, TS, JSX, TSX, JAVA, GO, RS, C, CPP, CS, PHP, RB, KT, SWIFT, SQL, SH and more</li>
              <li>Config and logs: JSON, YAML, TOML, XML, INI, LOG</li>
              <li>
                ZIP: a folder, project or codebase
                <span className="block text-xs text-gray-500 mt-1">Every file above inside it is indexed, folders included. Hidden files (like .env), .git, node_modules and lock files are skipped.</span>
              </li>
              <li>
                Images: JPG, PNG, BMP, TIFF, WEBP 
                <span className="block text-xs text-gray-500 mt-1">Text in images is read with OCR. Photos without text (products, charts, scenes) need local AI with an image model, chosen in Settings.</span>
              </li>
            </ul>
            {limits.enforced && (
            <p className="text-xs text-gray-500 dark:text-gray-400 mb-6 -mt-2">
              Limits: up to {limits.max_files} files and {limits.max_total_mb} MB per upload, {limits.max_file_mb} MB per file
              {limits.max_image_mb !== limits.max_file_mb ? ` (${limits.max_image_mb} MB per image)` : ''}.
              Scanned PDFs can have up to {limits.max_ocr_pages} pages that need OCR.
            </p>
            )}
            <div className="flex justify-end">
              <button 
                onClick={() => setShowSupportedFiles(false)}
                className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors focus:outline-none"
              >
                Got it
              </button>
            </div>
          </div>
        </div>
      )}

      <header data-entering={engineReady && !launchGone ? '' : undefined}
        data-tauri-drag-region
        className={`${isDesktop && isMacOS ? 'h-12' : 'h-10'} flex items-center bg-gray-50 dark:bg-gray-950 shrink-0 transition-colors duration-200 z-10 relative select-none ${
          isDesktop && isMacOS ? 'pr-3' : drawsOwnWindowControls ? 'pr-1' : 'pr-4'
        }`}
      >
        {/* Sidebar and search buttons: next to the traffic lights on a Mac, top-left elsewhere.
            While the sidebar is open this area is as wide as the sidebar, so the chat tabs start above the chat. */}
        <div
          data-tauri-drag-region
          className={`flex items-center gap-1 h-full shrink-0 transition-[width,padding] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none ${roomForLights ? 'pl-[92px]' : 'pl-3'}`}
          style={{ width: sidebarOpen ? 320 : (roomForLights ? 172 : 92) }}
        >
          <button
            type="button"
            onClick={toggleSidebar}
            className={TOP_BTN}
            title={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
            aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
            aria-expanded={sidebarOpen}
          >
            {sidebarOpen ? <PanelLeftClose className="w-[18px] h-[18px]" /> : <PanelLeftOpen className="w-[18px] h-[18px]" />}
          </button>
          <button
            type="button"
            onClick={() => setShowSearch(true)}
            className={TOP_BTN}
            title={`Search documents (${isMacOS ? '⌘' : 'Ctrl+'}K)`}
            aria-label="Search documents"
          >
            <Search className="w-[18px] h-[18px]" />
          </button>
        </div>

        {(chats.length > 1 || chats[0].messages.length > 0 || pendingChats.size > 0)
          ? <ChatTabs chats={chats} activeId={activeChat.id} onSelect={setActiveChatId} onClose={requestDeleteChat} onRename={renameChat} onPin={pinChat} />
          : <div data-tauri-drag-region className="flex-1 h-full" />}

        <div data-tauri-drag-region className="flex items-center gap-2 shrink-0 pl-2">

          {isDesktop && (
            <button
              onClick={() => openSettings()}
              className={TOP_BTN}
              title="Settings"
              aria-label="Settings"
            >
              <Settings className="w-[18px] h-[18px]" />
            </button>
          )}

          <button 
            onClick={toggleTheme}
            className={TOP_BTN}
            title={isDarkMode ? 'Light mode' : 'Dark mode'}
            aria-label={isDarkMode ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {isDarkMode ? <Sun className="w-[18px] h-[18px]" /> : <Moon className="w-[18px] h-[18px]" />}
          </button>

          {drawsOwnWindowControls && <WindowControls />}
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden" data-entering={engineReady && !launchGone ? '' : undefined}>
        
        <aside
          className={`bg-gray-50 dark:bg-gray-950 shrink-0 relative z-20 outline-none overflow-hidden transition-[width,opacity] duration-300 ease-out ${sidebarOpen ? 'w-80 opacity-100' : 'w-0 opacity-0'}`}
          inert={sidebarOpen ? undefined : ''}
          aria-hidden={sidebarOpen ? undefined : true}
        >
        <div className="w-80 h-full flex flex-col px-6 pb-6 pt-2">

          <h1 className="font-semibold text-gray-900 dark:text-white text-xl leading-tight tracking-tight mb-6 shrink-0">DocuMind</h1>
          
          <h2 className="text-xs font-semibold text-gray-500 dark:text-gray-400 tracking-wider mb-4 shrink-0">DOCUMENTS</h2>
          
          <input 
            type="file" 
            multiple
            accept={ACCEPTED_FILE_TYPES} 
            onChange={handleFileUpload} 
            ref={fileInputRef}
            className="hidden" 
            disabled={isUploading}
          />

          <div 
            onClick={isUploading ? undefined : triggerFilePicker}
            className={`relative border-2 border-dashed border-gray-300 dark:border-gray-700 rounded-xl p-6 flex flex-col items-center justify-center text-center transition-colors group bg-white dark:bg-gray-900 shrink-0 ${isUploading ? 'cursor-wait border-blue-400 dark:border-blue-500' : 'cursor-pointer hover:bg-gray-100 dark:hover:bg-gray-900'}`}
          >
            <div className="w-12 h-12 flex items-center justify-center mb-2 pointer-events-none">
              {isUploading ? (
                <div className="relative flex items-center justify-center">
                  <svg className="transform -rotate-90 w-12 h-12">
                    <circle
                      className="text-gray-200 dark:text-gray-700"
                      strokeWidth="4"
                      stroke="currentColor"
                      fill="transparent"
                      r={radius}
                      cx="24"
                      cy="24"
                    />
                    <circle
                      className="text-blue-500 transition-all duration-300 ease-out"
                      strokeWidth="4"
                      strokeDasharray={circumference}
                      strokeDashoffset={strokeDashoffset}
                      strokeLinecap="round"
                      stroke="currentColor"
                      fill="transparent"
                      r={radius}
                      cx="24"
                      cy="24"
                    />
                  </svg>
                  <span className="absolute text-[9px] font-bold text-blue-600 dark:text-blue-400">
                    {Math.round(uploadProgress)}%
                  </span>
                </div>
              ) : (
                <div className="w-10 h-10 bg-gray-50 dark:bg-gray-800 rounded-lg shadow-sm border border-gray-100 dark:border-gray-700 flex items-center justify-center group-hover:scale-105 transition-transform">
                  <FileText className="w-5 h-5 text-gray-400 dark:text-gray-500" />
                </div>
              )}
            </div>
            
            <p className={`text-sm font-medium pointer-events-none ${isUploading ? 'text-blue-600 dark:text-blue-400' : 'text-gray-700 dark:text-gray-300'}`}>
              {isUploading ? 'Indexing files...' : 'Drop files here'}
            </p>
            
            {isUploading ? (
              <p className="text-[11px] font-medium text-gray-500 dark:text-gray-400 mt-1 pointer-events-none">
                {uploadEta}
              </p>
            ) : (
              <>
                <p className="text-xs text-gray-400 dark:text-gray-500 mt-1 pointer-events-none">or click to browse</p>
                <p className="text-[10px] text-gray-400 dark:text-gray-600 mt-2 uppercase tracking-wide pointer-events-none">PDF · XLSX · DOCX · TXT · CSV · ZIP</p>
              </>
            )}
          </div>

          {documents.length > 0 && (
            <div className="flex items-center justify-between mt-8 mb-3 shrink-0">
              <h3 className="text-xs font-semibold text-gray-500 dark:text-gray-400 tracking-wider">INDEXED ({documents.length})</h3>
              <div className="flex gap-2 text-xs font-medium">
                {(() => {
                  const all = documents.length > 0 && documents.every(d => selectedDocs.has(d.id));
                  const none = selectedDocs.size === 0;
                  const look = (on) => `${on ? 'text-blue-600 dark:text-blue-400' : 'text-gray-400 hover:text-gray-600 dark:hover:text-gray-300'} hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded`;
                  return (
                    <>
                      <button onClick={selectAll} aria-pressed={all} className={look(all)}>All</button>
                      <span className="text-gray-300 dark:text-gray-700">|</span>
                      <button onClick={selectNone} aria-pressed={none} className={look(none)}>None</button>
                    </>
                  );
                })()}
              </div>
            </div>
          )}

          <div className="flex-1 relative min-h-0">
            {showScrollFade && (
              <div className="absolute bottom-0 left-0 right-0 h-16 bg-gradient-to-t from-gray-50 dark:from-gray-950 to-transparent z-20 pointer-events-none flex justify-center items-end pb-2 transition-opacity duration-300">
                <div className="w-8 h-1.5 bg-gray-400/50 dark:bg-gray-600/50 rounded-full"></div>
              </div>
            )}

            <div 
              ref={docListRef}
              onScroll={checkScroll}
              className="h-full overflow-y-auto pr-1 -mr-1 hide-scrollbar"
            >
              <div className="space-y-2 pb-6">
                {[...documents].reverse().map((doc) => (
                  <div key={doc.id} id={`doc-${doc.id}`}
                       onClick={(e) => pickDoc(doc, e)}
                       onKeyDown={(e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target === e.currentTarget) { e.preventDefault(); pickDoc(doc); } }}
                       tabIndex={0}
                       aria-current={pickedDoc === doc.id ? 'true' : undefined}
                       title="Click for questions about this document"
                       className={`relative group/doc flex items-start gap-3 p-3 bg-white dark:bg-gray-900 border rounded-lg shadow-sm cursor-pointer transition-[border-color,box-shadow] duration-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/40 ${highlightDoc === doc.id ? 'border-blue-500 ring-2 ring-blue-500/30' : pickedDoc === doc.id ? 'border-blue-500' : 'border-gray-200 dark:border-gray-700 hover:border-gray-300 dark:hover:border-gray-600'}`}>
                    <input 
                      type="checkbox" 
                      checked={selectedDocs.has(doc.id)}
                      onChange={() => toggleDoc(doc.id)}
                      className="mt-1 rounded border-gray-300 dark:border-gray-600 text-blue-600 focus:ring-blue-500 cursor-pointer bg-white dark:bg-gray-800 shrink-0" 
                    />
                    <div className="flex-1 min-w-0 relative">
                      {renamingDoc === doc.id ? (() => {
                        const ext = doc.name.match(/\.[A-Za-z0-9]+$/)?.[0] || '';
                        const stem = ext ? doc.name.slice(0, -ext.length) : doc.name;
                        return (
                          <div className="flex items-center gap-0.5">
                            <InlineRename
                              value={stem}
                              label="Document name"
                              maxLength={180}
                              onSave={(t) => { setRenamingDoc(null); renameDocument(doc, t + ext); }}
                              onCancel={() => setRenamingDoc(null)}
                              className="min-w-0 flex-1 -my-0.5 px-1.5 py-0.5 rounded-md border border-blue-500 bg-white dark:bg-gray-800 text-sm font-medium text-gray-900 dark:text-gray-100 ring-2 ring-blue-500/25 focus:outline-none"
                            />
                            {ext && <span className="text-sm text-gray-500 dark:text-gray-400 shrink-0">{ext}</span>}
                          </div>
                        );
                      })() : (
                        <FileTooltip text={doc.name}>
                          <p className="text-sm font-medium text-gray-900 dark:text-gray-200 truncate cursor-default pr-5">
                            {doc.name}
                          </p>
                        </FileTooltip>
                      )}
                      <p className="text-xs text-gray-500 dark:text-gray-400 mt-0.5">{doc.chunks} chunks</p>
                    </div>

                    {renamingDoc !== doc.id && (
                      <div className={`absolute right-2 top-2.5 ${docMenuFor === doc.id ? '' : 'opacity-0 group-hover/doc:opacity-100 focus-within:opacity-100'} transition-opacity`}>
                        <ActionMenu
                          label={`Options for ${doc.name}`}
                          onOpenChange={(o) => setDocMenuFor(o ? doc.id : null)}
                          buttonClassName="p-1 rounded-md text-gray-400 hover:text-gray-700 dark:hover:text-gray-200 hover:bg-gray-100 dark:hover:bg-gray-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
                          items={[
                            { label: 'Rename', icon: Pencil, onSelect: () => setRenamingDoc(doc.id) },
                            { label: 'View file', icon: Eye, onSelect: () => openViewer('file', doc) },
                            { label: 'Show chunks', icon: Layers, onSelect: () => openViewer('chunks', doc) },
                            { label: 'Delete', icon: Trash2, danger: true, onSelect: () => setDeleteConfirmId(doc.id) },
                          ]}
                        />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="pt-4 mt-1 border-t border-gray-200 dark:border-gray-800 shrink-0">
            <button
              type="button"
              onClick={toggleHowTo}
              aria-expanded={!howToHidden}
              aria-controls="how-to-use"
              className="w-full flex items-center justify-between text-xs font-semibold text-gray-500 dark:text-gray-400 tracking-wider focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded"
            >
              HOW TO USE
              <span className="flex items-center gap-1 font-medium tracking-normal text-[11px] text-gray-400 dark:text-gray-500">
                {howToHidden ? 'Show' : 'Hide'}
                <ChevronDown className={`w-3.5 h-3.5 transition-transform duration-300 ${howToHidden ? 'rotate-180' : ''}`} />
              </span>
            </button>
            <div id="how-to-use" className={`grid transition-[grid-template-rows,opacity] duration-300 ease-out ${howToHidden ? 'grid-rows-[0fr] opacity-0' : 'grid-rows-[1fr] opacity-100'}`} inert={howToHidden ? '' : undefined}>
            <div className="overflow-hidden">
            <ol className="space-y-4 text-sm text-gray-500 dark:text-gray-400 pt-4">
              <li className="flex gap-3 items-start">
                <span className="w-5 h-5 bg-gray-200 dark:bg-gray-800 rounded-full flex items-center justify-center text-[10px] font-bold text-gray-600 dark:text-gray-300 shrink-0">1</span>
                <span>
                  Upload one or more <button onClick={() => setShowSupportedFiles(true)} className="text-blue-600 dark:text-blue-400 font-medium hover:underline focus:outline-none">supported files</button>
                </span>
              </li>
              <li className="flex gap-3 items-start">
                <span className="w-5 h-5 bg-gray-200 dark:bg-gray-800 rounded-full flex items-center justify-center text-[10px] font-bold text-gray-600 dark:text-gray-300 shrink-0">2</span>
                <span>Select docs to search using checkboxes</span>
              </li>
              <li className="flex gap-3 items-start">
                <span className="w-5 h-5 bg-gray-200 dark:bg-gray-800 rounded-full flex items-center justify-center text-[10px] font-bold text-gray-600 dark:text-gray-300 shrink-0">3</span>
                <span>Ask anything about docs</span>
              </li>
              <li className="flex gap-3 items-start">
                <span className="w-5 h-5 bg-gray-200 dark:bg-gray-800 rounded-full flex items-center justify-center text-[10px] font-bold text-gray-600 dark:text-gray-300 shrink-0">4</span>
                <span>Get LLM-generated responses</span>
              </li>
            </ol>
            </div>
            </div>
          </div>
        </div>
        </aside>

        <main className="flex-1 flex flex-col bg-white dark:bg-gray-900 min-w-0 transition-colors duration-200 z-10 relative overflow-hidden rounded-tl-2xl border-t border-l border-gray-200 dark:border-gray-800">
          
          <div className="h-14 border-b border-gray-100 dark:border-gray-800 flex items-center justify-between px-6 shrink-0 bg-white dark:bg-gray-900">
            <div className="flex items-center gap-3">
              {selectedDocs.size > 0 ? (
                <button
                  type="button"
                  onClick={() => setShowDocsTable(true)}
                  title="See and choose the documents answers come from"
                  className="px-3 py-1 bg-green-50 dark:bg-green-900/20 hover:bg-green-100 dark:hover:bg-green-900/40 text-green-700 dark:text-green-400 rounded-md text-sm font-normal border border-green-200 dark:border-green-800/50 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-green-500"
                >
                  {selectedDocs.size === 1 ? 'Active document' : 'Active documents'}: {selectedDocs.size}
                </button>
              ) : null}
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={startNewChat}
                className="p-2 rounded-lg text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-gray-100 hover:bg-gray-100 dark:hover:bg-gray-800 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
                title="New chat"
                aria-label="New chat"
              >
                <Plus className="w-[18px] h-[18px]" />
              </button>
              <button
                type="button"
                onClick={() => requestDeleteChat(activeChat.id)}
                disabled={chats.length === 1 && messages.length === 0}
                className="p-2 rounded-lg text-gray-500 dark:text-gray-400 hover:text-red-600 dark:hover:text-red-400 hover:bg-red-50 dark:hover:bg-red-900/20 disabled:opacity-40 disabled:pointer-events-none transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-red-400"
                title="Delete this chat"
                aria-label="Delete this chat"
              >
                <Trash2 className="w-[18px] h-[18px]" />
              </button>
            </div>
          </div>

          <div ref={chatScrollRef} onScroll={onChatScroll} className="flex-1 overflow-y-auto p-6 bg-gray-50/30 dark:bg-gray-900/50">
            {messages.length === 0 && !isTyping ? (
              <div key={activeChat.id} className="h-full flex flex-col items-center justify-center text-center px-6 pb-10 empty-in">
                <Logo className="w-[72px] h-[72px] mb-6 drop-shadow-sm" />
                <h2 className="text-[27px] leading-snug font-semibold tracking-tight text-gray-800 dark:text-gray-100 max-w-lg text-balance">
                  Get answers from your PDFs, spreadsheets, slides and photos
                </h2>
              </div>
            ) : (
            <div className="max-w-3xl mx-auto w-full space-y-7">
              {messages.map((msg, idx) => (
                <div key={msg.id || idx} className={`flex ${msg.role === 'user' ? 'justify-end' : ''}`}>
                  
                  <div className={`flex flex-col ${msg.role === 'user' ? 'max-w-[80%] items-end' : 'w-full items-start'}`}>
                    
                    {editingMsgId === msg.id ? (
                      <div className="flex flex-col gap-2 w-full min-w-[300px]">
                        <textarea
                          value={editContent}
                          onChange={(e) => setEditContent(e.target.value)}
                          className="w-full p-3 bg-white dark:bg-gray-800 border-2 border-blue-500 rounded-2xl text-sm focus:outline-none text-gray-900 dark:text-gray-100 resize-none"
                          rows={3}
                        />
                        <div className="flex gap-2 justify-end">
                          <button onClick={cancelEdit} className="px-3 py-1.5 text-xs font-medium text-gray-600 dark:text-gray-300 bg-gray-100 dark:bg-gray-800 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-700 focus:outline-none">
                            Cancel
                          </button>
                          <button onClick={() => saveEdit(msg.id)} className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 focus:outline-none">
                            Save
                          </button>
                        </div>
                      </div>
                    ) : msg.role === 'user' ? (
                      <div
                        className="px-5 py-3 rounded-2xl rounded-tr-sm text-[14.5px] leading-relaxed bg-blue-600 text-white whitespace-pre-wrap"
                        dangerouslySetInnerHTML={{ __html: msg.content.replace(/\n/g, '<br/>') }}
                      />
                    ) : (
                      msg.thinking && !msg.content
                        ? <ThinkingNow since={msg.thinkingSince} progress={msg.progress} />
                        : <>
                            {msg.thoughtFor && (
                              <p className="mb-1.5 text-xs text-gray-400 dark:text-gray-500 select-none">
                                {msg.readParts ? `Read the whole document in ${msg.readParts} part${msg.readParts === 1 ? '' : 's'} · ${msg.thoughtFor}s` : `Thought for ${msg.thoughtFor}s`}
                              </p>
                            )}
                            <AnswerText html={msg.content} animate={!!msg.animate} live={!!msg.live} follow={followLine} />
                          </>
                    )}
                    
                    {msg.report && (
                      <button type="button" onClick={() => reportProblem(msg.report)}
                              className="mt-2 px-1 inline-flex items-center gap-1 text-xs font-medium text-gray-500 dark:text-gray-400 hover:text-blue-600 dark:hover:text-blue-400 focus:outline-none">
                        <AlertTriangle className="w-3.5 h-3.5" /> Report this problem
                      </button>
                    )}

                    {editingMsgId !== msg.id && msg.role === 'user' && (
                      <div className="flex items-center gap-3 mt-2 px-1">
                        <div className="relative">
                          <button onClick={() => handleCopy(msg.id, msg.content)} className="text-gray-400 hover:text-blue-500 dark:hover:text-blue-400 transition-colors focus:outline-none" title="Copy">
                            <Copy className="w-3.5 h-3.5" />
                          </button>
                          {copiedId === msg.id && (
                            <span className="absolute top-full mt-1 left-1/2 -translate-x-1/2 bg-gray-800 text-white text-[10px] px-2 py-0.5 rounded shadow whitespace-nowrap z-10">
                              Copied
                            </span>
                          )}
                        </div>
                        <button onClick={() => startEditing(msg.id, msg.content)} className="text-gray-400 hover:text-blue-500 dark:hover:text-blue-400 transition-colors focus:outline-none" title="Edit">
                          <Edit2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    )}

                  </div>
                </div>
              ))}
              
              {isTyping && !(lastMsg && (lastMsg.live || lastMsg.thinking)) && (
                <div className="h-7 flex items-center" role="status" aria-label="DocuMind is answering">
                  <span className="thinking-dot" />
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
            )}
          </div>

          <div className="p-4 border-t border-gray-200 dark:border-gray-800 bg-white dark:bg-gray-900 shrink-0">
            <div className="max-w-4xl mx-auto w-full">
              <div
                aria-hidden={!questionsRowOpen}
                className={`grid transition-[grid-template-rows,opacity] duration-300 ease-out motion-reduce:transition-none ${questionsRowOpen ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'}`}
              >
              <div className="overflow-hidden min-h-0">
              <div className="flex items-center gap-2 mb-3 pb-1 min-w-0">
                <span className="text-xs text-gray-400 dark:text-gray-500 shrink-0">Try asking:</span>
                {questionsLoading && shownQuestions.length === 0 && (
                  <div className="flex items-center gap-2 min-w-0" aria-label="Finding questions about the new document">
                    {[132, 168, 120].map((w, i) => (
                      <span key={i} style={{ width: w, animationDelay: `${i * 120}ms` }} className="h-[30px] rounded-full bg-gray-100 dark:bg-gray-800 animate-pulse" />
                    ))}
                  </div>
                )}
                <div className={`flex items-center gap-2 min-w-0 transition-[opacity,transform] duration-300 ease-out motion-reduce:transition-none ${questionsFading || shownQuestions.length === 0 ? 'opacity-0 translate-y-1' : 'opacity-100 translate-y-0'}`}>
                  {suggestedQuestions.map((q) => (
                    <button
                      key={q}
                      onClick={() => handleSendMessage(q)}
                      disabled={isTyping}
                      title={q}
                      className="min-w-0 truncate px-3 py-1.5 bg-gray-50 dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-full text-xs text-gray-600 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-700 disabled:opacity-60 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
              </div>
              </div>

              <div className="relative flex items-end">
                <textarea
                  ref={textareaRef}
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={handleKeyDown}
                  onMouseDown={flashPrompt}
                  onFocus={flashPrompt}
                  placeholder="Ask a question about your documents or how to use DocuMind..."
                  disabled={isTyping}
                  rows={1}
                  className={`prompt-input ${promptFlash ? 'prompt-flash ' : ''}w-full pl-5 pr-14 py-4 bg-gray-50 dark:bg-gray-800 border border-gray-200 dark:border-gray-700 text-gray-900 dark:text-gray-100 rounded-2xl text-[15px] focus:outline-none disabled:opacity-50 resize-none overflow-y-auto max-h-[150px] hide-scrollbar`}
                />
                <button 
                  onClick={() => handleSendMessage(input)}
                  disabled={!input.trim() || isTyping}
                  className="absolute right-2 bottom-2 p-2.5 bg-white dark:bg-gray-700 border border-gray-200 dark:border-gray-600 rounded-xl hover:bg-gray-50 dark:hover:bg-gray-600 disabled:opacity-50 disabled:cursor-not-allowed transition-colors focus:outline-none"
                >
                  <Send className="w-4 h-4 text-gray-600 dark:text-gray-300" />
                </button>
              </div>
              <p className="text-center text-[10px] text-gray-400 dark:text-gray-500 mt-2">
                Enter to send · Shift+Enter for new line
              </p>
            </div>
          </div>
        </main>
      </div>
      <DropOverlay show={dragging} />
    </div>
  );
}