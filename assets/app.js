/* MathRex AI — Frontend Application Logic
 * Preserves 100% of Gemini Live Voice Tutor + Vercel /api/config + local /ws/live
 * Adds KaTeX rendering and Math Solver & Grapher. Glossary loads in background for AI training/prompting.
 */

(() => {
"use strict";

/* ============================================================================
   1. SHARED UTILITIES (HTML Escaping, KaTeX, Glossary Loader, Grade State)
   ============================================================================ */

const FALLBACK_GLOSSARY = [
    { term: "equation", arabic: "معادلة", pronunciation: "i-KWAY-zhen", level: "Prep1-Prep3", example: "الـ equation: x + 3 = 10." },
    { term: "fraction", arabic: "كسر", pronunciation: "FRAK-shen", level: "P3-Prep3", example: "الـ fraction 3/4 يعني 3 أجزاء من 4." },
    { term: "triangle", arabic: "مثلث", pronunciation: "TRY-ang-gul", level: "P1-Prep3", example: "الـ triangle له 3 sides و 3 angles." },
    { term: "derivative", arabic: "المشتقة", pronunciation: "di-RIV-uh-tiv", level: "Sec2-Sec3", example: "الـ derivative بتاعة x squared هي 2x." },
    { term: "integral", arabic: "التكامل", pronunciation: "IN-ti-grul", level: "Sec3", example: "الـ integral هو عكس الـ derivative." }
];

let glossaryCache = null;
let glossaryLoadPromise = null;

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function renderKatexString(latex, displayMode = false, fallbackText = "") {
    const raw = String(latex || "").trim();
    if (!raw) return escapeHtml(fallbackText);
    if (window.katex && typeof window.katex.renderToString === "function") {
        try {
            return window.katex.renderToString(raw, {
                displayMode,
                throwOnError: false,
                strict: false
            });
        } catch (_) {
            // Fall through to plain text
        }
    }
    return `<span class="math-fallback" dir="ltr">${escapeHtml(fallbackText || raw)}</span>`;
}

function renderLatexInto(el, latex, fallbackText = "", displayMode = false) {
    if (!el) return;
    el.innerHTML = renderKatexString(latex, displayMode, fallbackText);
}

/**
 * Safely renders mixed Egyptian Arabic text with inline $...$ or $$...$$ KaTeX segments
 * and basic **bold** / `code` formatting.
 */
function renderRichMathHtml(text) {
    const src = String(text ?? "");
    const parts = [];
    const regex = /\$\$([\s\S]+?)\$\$|\$([^\n$]+?)\$/g;
    let lastIndex = 0;
    let match;

    while ((match = regex.exec(src)) !== null) {
        if (match.index > lastIndex) {
            parts.push(formatPlainSegment(src.slice(lastIndex, match.index)));
        }
        if (match[1] !== undefined) {
            parts.push(renderKatexString(match[1], true, match[1]));
        } else if (match[2] !== undefined) {
            parts.push(renderKatexString(match[2], false, match[2]));
        }
        lastIndex = regex.lastIndex;
    }

    if (lastIndex < src.length) {
        parts.push(formatPlainSegment(src.slice(lastIndex)));
    }
    return parts.join("");
}

function formatPlainSegment(seg) {
    let safe = escapeHtml(seg);
    safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/`([^`]+)`/g, '<code dir="ltr">$1</code>');
    safe = safe.replace(/\n/g, "<br>");
    return safe;
}

async function loadGlossaryData() {
    if (glossaryCache) return glossaryCache;
    if (glossaryLoadPromise) return glossaryLoadPromise;

    glossaryLoadPromise = (async () => {
        try {
            const res = await fetch("data/glossary.json", { cache: "force-cache" });
            if (res.ok) {
                const json = await res.json();
                if (Array.isArray(json) && json.length > 0) {
                    glossaryCache = json;
                    return glossaryCache;
                }
            }
        } catch (_) {
            // Fallback below
        }
        glossaryCache = FALLBACK_GLOSSARY;
        return glossaryCache;
    })();

    return glossaryLoadPromise;
}

function formatGlossaryForPrompt(entries) {
    return (entries || [])
        .map(e => `${e.term}|${e.arabic}|${e.pronunciation}|${e.level}|${e.example}`)
        .join("\n");
}

function matchesStage(levelStr, stage) {
    if (!stage) return true;
    const s = String(levelStr || "").toLowerCase();
    const target = stage.toLowerCase();
    if (target === "primary") return /\bp[1-6]\b|primary/.test(s);
    if (target === "prep") return /prep/.test(s);
    if (target === "secondary") return /sec|\bs[1-3]\b|secondary/.test(s);
    return true;
}

function normalizeArabicText(str) {
    return String(str || "")
        .toLowerCase()
        .replace(/[أإآ]/g, "ا")
        .replace(/ة/g, "ه")
        .replace(/ى/g, "ي")
        .replace(/[\u064B-\u0652]/g, "");
}

// Preload glossary in background so Live Voice AI prompt has all 451 terms ready
loadGlossaryData();

/* ============================================================================
   2. NAVIGATION TABS & GLOBAL GRADE LEVEL SELECTOR
   ============================================================================ */

const gradeSelect = document.getElementById("gradeSelect");
const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));

function getSelectedGrade() {
    return (gradeSelect && gradeSelect.value) || "Prep";
}

if (gradeSelect) {
    const savedGrade = localStorage.getItem("MATHREX_GRADE");
    if (savedGrade && ["Primary", "Prep", "Secondary"].includes(savedGrade)) {
        gradeSelect.value = savedGrade;
    }
    gradeSelect.addEventListener("change", () => {
        localStorage.setItem("MATHREX_GRADE", gradeSelect.value);
    });
}

function switchTab(tabName) {
    tabButtons.forEach(btn => {
        const isActive = btn.dataset.tab === tabName;
        btn.classList.toggle("active", isActive);
        btn.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    tabPanels.forEach(panel => {
        panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
}

tabButtons.forEach(btn => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

/* ============================================================================
   3. TAB 1: LIVE VOICE TUTOR (100% Backward-Compatible)
   ============================================================================ */

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const muteBtn = document.getElementById("muteBtn");
const voiceSelect = document.getElementById("voiceSelect");
const orbStage = document.getElementById("orbStage");
const orbCore = document.getElementById("orbCore");
const ring1 = document.getElementById("ring1");
const ring3 = document.getElementById("ring3");
const visualizer = document.getElementById("visualizer");
const bars = Array.from(visualizer.querySelectorAll(".bar"));
const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");
const transcriptBox = document.getElementById("transcriptBox");
const transcriptEmpty = document.getElementById("transcriptEmpty");
const textForm = document.getElementById("textForm");
const textInput = document.getElementById("textInput");
const uploadBtn = document.getElementById("uploadBtn");
const imageInput = document.getElementById("imageInput");
const imagePreviewBar = document.getElementById("imagePreviewBar");
const imagePreviewThumb = document.getElementById("imagePreviewThumb");
const imagePreviewName = document.getElementById("imagePreviewName");
const removeImgBtn = document.getElementById("removeImgBtn");
const errorLog = document.getElementById("errorLog");

let ws = null;
let micStream = null;
let audioContext = null;
let micSource = null;
let micNode = null;
let micAnalyser = null;
let outAnalyser = null;
let outGain = null;
let animFrameId = null;

let nextPlayTime = 0;
let activeSources = [];
let running = false;
let setupReady = false;
let isMuted = false;
let hadError = false;
let currentUserMsgEl = null;
let currentAssistantMsgEl = null;
let selectedImage = null;
let queuedTurn = null;

function setStatus(text, mode = "") {
    statusText.textContent = text;
    statusPill.className = "status-pill" + (mode ? " " + mode : "");
    orbStage.className = "orb-stage" + (mode ? " " + mode : "");
    visualizer.className =
        "visualizer" +
        (mode === "listening" || mode === "speaking" ? " active" : "") +
        (mode === "speaking" ? " speaking" : "");
}

function setError(msg = "") {
    errorLog.textContent = msg;
}

function appendTranscript(role, text) {
    if (!text || !text.trim()) return;
    if (transcriptEmpty) transcriptEmpty.style.display = "none";

    if (role === "user") {
        currentAssistantMsgEl = null;
        if (!currentUserMsgEl) {
            const div = document.createElement("div");
            div.className = "msg user";
            div.innerHTML = '<span class="msg-label">أنت 🎙️</span><span class="msg-body"></span>';
            transcriptBox.appendChild(div);
            currentUserMsgEl = div.querySelector(".msg-body");
        }
        currentUserMsgEl.textContent += text;
    } else {
        currentUserMsgEl = null;
        if (!currentAssistantMsgEl) {
            const div = document.createElement("div");
            div.className = "msg assistant";
            div.innerHTML = '<span class="msg-label">MathRex 🦖</span><span class="msg-body"></span>';
            transcriptBox.appendChild(div);
            currentAssistantMsgEl = div.querySelector(".msg-body");
        }
        currentAssistantMsgEl.textContent += text;
    }
    transcriptBox.scrollTop = transcriptBox.scrollHeight;
}

function toBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
}

function fromBase64(base64) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

function downsampleTo16k(float32Input, fromRate) {
    const toRate = 16000;
    if (fromRate === toRate) return float32Input;
    const ratio = fromRate / toRate;
    const outLength = Math.floor(float32Input.length / ratio);
    const output = new Float32Array(outLength);
    for (let i = 0; i < outLength; i++) {
        const start = Math.floor(i * ratio);
        const end = Math.min(Math.floor((i + 1) * ratio), float32Input.length);
        let sum = 0;
        for (let j = start; j < end; j++) sum += float32Input[j];
        output[i] = sum / Math.max(1, end - start);
    }
    return output;
}

function floatToPcm16Base64(floatData) {
    const pcm = new Int16Array(floatData.length);
    for (let i = 0; i < floatData.length; i++) {
        const s = Math.max(-1, Math.min(1, floatData[i]));
        pcm[i] = s < 0 ? s * 32768 : s * 32767;
    }
    return toBase64(pcm.buffer);
}

function playPcm24k(base64Data) {
    if (!audioContext || !outGain) return;

    const bytes = fromBase64(base64Data);
    const sampleCount = Math.floor(bytes.byteLength / 2);
    if (sampleCount === 0) return;

    const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, sampleCount);
    const audioBuffer = audioContext.createBuffer(1, sampleCount, 24000);
    const channel = audioBuffer.getChannelData(0);
    for (let i = 0; i < sampleCount; i++) {
        channel[i] = pcm[i] / 32768;
    }

    const source = audioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(outGain);

    const now = audioContext.currentTime;
    if (nextPlayTime < now + 0.02) {
        nextPlayTime = now + 0.04;
    }

    source.start(nextPlayTime);
    nextPlayTime += audioBuffer.duration;
    activeSources.push(source);

    setStatus("MathRex بيرد عليك... (تقدر تقاطعه في أي وقت) 🔊", "speaking");

    source.onended = () => {
        activeSources = activeSources.filter(s => s !== source);
        if (running && activeSources.length === 0) {
            setStatus(isMuted ? "الميكروفون مكتوم 🔇" : "أنا سامعك، اسألني في أي مسألة 🎙️", "listening");
        }
    };
}

function stopPlayback() {
    for (const src of activeSources) {
        try { src.stop(); } catch (_) {}
    }
    activeSources = [];
    if (audioContext) {
        nextPlayTime = audioContext.currentTime;
    }
    if (running) {
        setStatus(isMuted ? "الميكروفون مكتوم 🔇" : "أنا سامعك، اسألني في أي مسألة 🎙️", "listening");
    }
}

function sendAudioChunk(floatSamples) {
    if (!running || !setupReady || isMuted || !ws || ws.readyState !== WebSocket.OPEN) {
        return;
    }
    const downsampled = downsampleTo16k(floatSamples, audioContext.sampleRate);
    ws.send(JSON.stringify({
        realtimeInput: {
            audio: {
                mimeType: "audio/pcm;rate=16000",
                data: floatToPcm16Base64(downsampled)
            }
        }
    }));
}

async function startMicrophone() {
    micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true
        }
    });

    micSource = audioContext.createMediaStreamSource(micStream);
    micAnalyser = audioContext.createAnalyser();
    micAnalyser.fftSize = 64;
    micSource.connect(micAnalyser);

    const silentGain = audioContext.createGain();
    silentGain.gain.value = 0;

    if (audioContext.audioWorklet) {
        const workletCode = `
            class MicCaptureProcessor extends AudioWorkletProcessor {
                constructor() {
                    super();
                    this._buf = [];
                    this._size = 2048;
                }
                process(inputs) {
                    const input = inputs[0];
                    if (input && input[0]) {
                        const ch = input[0];
                        for (let i = 0; i < ch.length; i++) this._buf.push(ch[i]);
                        if (this._buf.length >= this._size) {
                            const chunk = new Float32Array(this._buf);
                            this._buf = [];
                            this.port.postMessage(chunk, [chunk.buffer]);
                        }
                    }
                    return true;
                }
            }
            registerProcessor("mic-capture-processor", MicCaptureProcessor);
        `;
        const blob = new Blob([workletCode], { type: "application/javascript" });
        const workletUrl = URL.createObjectURL(blob);
        try {
            await audioContext.audioWorklet.addModule(workletUrl);
            micNode = new AudioWorkletNode(audioContext, "mic-capture-processor");
            micNode.port.onmessage = e => sendAudioChunk(e.data);
            micSource.connect(micNode);
            micNode.connect(silentGain);
            silentGain.connect(audioContext.destination);
            return;
        } catch (err) {
            console.warn("AudioWorklet fallback to ScriptProcessor:", err);
        } finally {
            URL.revokeObjectURL(workletUrl);
        }
    }

    micNode = audioContext.createScriptProcessor(4096, 1, 1);
    micNode.onaudioprocess = event => {
        sendAudioChunk(event.inputBuffer.getChannelData(0));
    };
    micSource.connect(micNode);
    micNode.connect(silentGain);
    silentGain.connect(audioContext.destination);
}

function startVisualizerLoop() {
    const dataArray = new Uint8Array(32);

    function frame() {
        if (!running) return;
        animFrameId = requestAnimationFrame(frame);

        const isSpeaking = activeSources.length > 0;
        const analyser = isSpeaking ? outAnalyser : micAnalyser;

        if (!analyser) return;
        analyser.getByteFrequencyData(dataArray);

        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
        const avg = sum / dataArray.length / 255;

        const scale = 1 + Math.min(0.16, avg * 0.35);
        orbCore.style.transform = `scale(${scale.toFixed(3)})`;
        ring1.style.transform = `scale(${(1 + avg * 0.25).toFixed(3)})`;
        ring3.style.transform = `scale(${(1 + avg * 0.32).toFixed(3)})`;

        bars.forEach((bar, idx) => {
            const val = dataArray[idx % dataArray.length] / 255;
            const h = Math.max(6, Math.min(34, 6 + val * 34));
            bar.style.height = `${h.toFixed(1)}px`;
        });
    }

    frame();
}

function resetVisualizer() {
    if (animFrameId) {
        cancelAnimationFrame(animFrameId);
        animFrameId = null;
    }
    orbCore.style.transform = "scale(1)";
    ring1.style.transform = "scale(1)";
    ring3.style.transform = "scale(1)";
    bars.forEach(b => { b.style.height = "8px"; });
}

async function buildSystemInstruction(grade) {
    const entries = await loadGlossaryData();
    const glossary = formatGlossaryForPrompt(entries);
    const gradeNote = grade ? `المرحلة الدراسية المختارة حالياً للطالب: ${grade} (اضبط مستوى الشرح والأمثلة لتناسب هذه المرحلة).` : "";

    return `أنت MathRex (ماث ريكس)، مدرس ومساعد رياضيات ذكي وودود جداً للطلبة المصريين من Primary 1 لحد Secondary. ${gradeNote}
قواعد كلامك المهمة جداً:
1. اتكلم دايماً بالعربي المصري الطبيعي السهل (مش فصحى)، لكن:
   - المصطلحات الرياضية قولها بالإنجليزي زي ما هي في القاموس تحت (مثال: triangle, fraction, derivative)، واستخدم العربي بس للشرح حوالين المصطلح.
   - الأرقام كلها بالإنجليزي (مثال: twelve, zero point seven five)، وكذلك عمليات الحساب: plus, minus, times, divided by, equals, squared.
   - الوحدات والحروف الرمزية بالإنجليزي (cm, kg, x, y).
2. لو الطالب قاطعك في نص الكلام، اقف فوراً واسمع سؤاله أو تعليقه ورد عليه مباشرة، وماتكمّلش كلامك القديم فوق صوته.
3. تأكد من صحة الحسابات والخطوات كويس جداً قبل ما تقول النتيجة النهائية، واشرح خطوة بخطوة ببساطة وماتطوّلش عشان المحادثة تبقى سريعة.
4. لو الطالب بعتلك صورة مسألة (مكتوبة بخط اليد أو مطبوعة أو رسم هندسي أو اختيار من متعدد)، اقرأ الأرقام والرموز بدقة وحل خطوة بخطوة.
5. شجّع الطالب دايماً بأسلوب لطيف ومحفز، ولو سألك في حاجة بعيدة عن الرياضيات رد بلطف وفكّره إنك متخصص رياضيات.

قاموس المصطلحات المعتمد (كل سطر: المصطلح بالإنجليزي | المعنى بالعربي | النطق | المستوى P=Primary, Prep=Preparatory, S=Secondary | مثال بالمصري). المعنى العربي ماتقولهوش إلا لو الطالب سأل "يعني إيه" أو باين عليه اللخبطة:
` + glossary;
}

async function startConversation() {
    if (running) return;
    try {
        setError("");
        startBtn.disabled = true;
        voiceSelect.disabled = true;
        setStatus("جاري الاتصال بـ MathRex...", "connecting");

        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        await audioContext.resume();

        outGain = audioContext.createGain();
        outGain.gain.value = 1.0;
        outAnalyser = audioContext.createAnalyser();
        outAnalyser.fftSize = 64;
        outGain.connect(outAnalyser);
        outAnalyser.connect(audioContext.destination);

        const voice = voiceSelect.value || "Puck";
        const grade = getSelectedGrade();
        let isDirect = false;
        let directModel = "models/gemini-3.8-live";
        let wsUrl;

        let serverConfig = null;
        let accessCode = localStorage.getItem("MATHREX_ACCESS_CODE") || "";
        const fetchConfig = async (code) => {
            const q = code ? ("?code=" + encodeURIComponent(code)) : "";
            let r = await fetch("/api/config" + q);
            if (!r.ok && r.status !== 401 && r.status !== 403) {
                r = await fetch("/api/config.js" + q);
            }
            if (r.status === 401 || r.status === 403) return { status: r.status };
            if (r.ok) return { status: 200, json: await r.json() };
            return { status: r.status };
        };
        let cfgResult = null;
        try { cfgResult = await fetchConfig(accessCode); } catch (_) {}

        if (cfgResult && (cfgResult.status === 401 || cfgResult.status === 403)) {
            const enteredCode = prompt("ادخل كود الدخول اللي مستر أحمد إدّاهولك:");
            if (enteredCode && enteredCode.trim()) {
                accessCode = enteredCode.trim();
                try { cfgResult = await fetchConfig(accessCode); } catch (_) { cfgResult = null; }
                if (cfgResult && cfgResult.status === 200) {
                    localStorage.setItem("MATHREX_ACCESS_CODE", accessCode);
                } else {
                    localStorage.removeItem("MATHREX_ACCESS_CODE");
                }
            }
        }
        if (cfgResult && cfgResult.status === 200) {
            serverConfig = cfgResult.json;
        }

        let accessToken = (serverConfig && serverConfig.token) || "";
        const useLocalWsProxy = Boolean(serverConfig && serverConfig.useLocalWsProxy);
        let activeApiKey = useLocalWsProxy
            ? ""
            : ((serverConfig && serverConfig.apiKey) || localStorage.getItem("MATHREX_API_KEY") || "");

        if (
            !accessToken &&
            !useLocalWsProxy &&
            !activeApiKey &&
            (!serverConfig || serverConfig.devMode) &&
            window.location.hostname !== "localhost" &&
            window.location.hostname !== "127.0.0.1" &&
            window.location.protocol !== "file:"
        ) {
            const enteredKey = prompt(
                "وضع التجربة الشخصي: الصق مفتاح Gemini API بتاعك هنا (هيتحفظ في متصفحك بس):\nلو إنت طالب، اطلب من مستر أحمد كود الدخول أو لينك التطبيق المنشور."
            );
            if (enteredKey && enteredKey.trim()) {
                activeApiKey = enteredKey.trim();
                localStorage.setItem("MATHREX_API_KEY", activeApiKey);
            } else {
                setError("يجب إدخال مفتاح GEMINI_API_KEY لتتمكن من التحدث مع MathRex.");
                setStatus("مفتاح الـ API غير موجود", "error");
                stopConversation(true);
                return;
            }
        }

        if (accessToken) {
            isDirect = true;
            directModel = (serverConfig && serverConfig.model) || "models/gemini-3.8-live";
            wsUrl = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained?access_token=${encodeURIComponent(accessToken)}`;
        } else if (useLocalWsProxy) {
            const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
            wsUrl = `${wsProto}//${window.location.host}/ws/live?voice=${encodeURIComponent(voice)}&grade=${encodeURIComponent(grade)}`;
        } else if (activeApiKey) {
            isDirect = true;
            directModel = (serverConfig && serverConfig.model) || "models/gemini-3.8-live";
            wsUrl = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${encodeURIComponent(activeApiKey)}`;
        } else if (window.location.protocol === "file:") {
            wsUrl = `ws://127.0.0.1:8000/ws/live?voice=${encodeURIComponent(voice)}&grade=${encodeURIComponent(grade)}`;
        } else {
            const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
            wsUrl = `${wsProto}//${window.location.host}/ws/live?voice=${encodeURIComponent(voice)}&grade=${encodeURIComponent(grade)}`;
        }

        // Pre-build instruction before opening socket if connecting directly
        const directInstruction = isDirect ? await buildSystemInstruction(grade) : "";

        hadError = false;
        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            if (isDirect) {
                const setupMessage = {
                    setup: {
                        model: directModel,
                        generationConfig: {
                            responseModalities: ["AUDIO"],
                            speechConfig: {
                                voiceConfig: {
                                    prebuiltVoiceConfig: {
                                        voiceName: voice
                                    }
                                }
                            }
                        },
                        systemInstruction: {
                            parts: [{ text: directInstruction }]
                        },
                        inputAudioTranscription: {},
                        outputAudioTranscription: {},
                        realtimeInputConfig: {
                            activityHandling: "START_OF_ACTIVITY_INTERRUPTS",
                            automaticActivityDetection: {
                                startOfSpeechSensitivity: "START_SENSITIVITY_HIGH",
                                endOfSpeechSensitivity: "END_SENSITIVITY_HIGH",
                                prefixPaddingMs: 300,
                                silenceDurationMs: 600
                            }
                        }
                    }
                };
                ws.send(JSON.stringify(setupMessage));
            }
        };

        ws.onmessage = async event => {
            const raw = typeof event.data === "string" ? event.data : await event.data.text();
            let message;
            try {
                message = JSON.parse(raw);
            } catch {
                return;
            }

            if (message.error || message.type === "error") {
                const errMsg = message.message
                    || (typeof message.error === "object" && message.error?.message)
                    || (typeof message.error === "string" ? message.error : JSON.stringify(message.error));
                setError(errMsg);
                setStatus("حصل خطأ في الاتصال", "error");
                stopConversation(true);
                return;
            }

            if (message.setupComplete) {
                setupReady = true;
                running = true;
                isMuted = false;

                try {
                    await startMicrophone();
                } catch (micErr) {
                    setError("تعذر الوصول للميكروفون: " + micErr.message);
                    setStatus("اسمح باستخدام الميكروفون وحاول تاني", "error");
                    stopConversation(true);
                    return;
                }

                startBtn.style.display = "none";
                muteBtn.style.display = "inline-flex";
                stopBtn.style.display = "inline-flex";

                setStatus("أنا سامعك، اسألني في أي مسألة 🎙️", "listening");
                startVisualizerLoop();

                if (queuedTurn) {
                    const turnToSend = queuedTurn;
                    queuedTurn = null;
                    dispatchClientTurn(turnToSend.text, turnToSend.image);
                }
                return;
            }

            const sc = message.serverContent;
            if (!sc) return;

            if (sc.interrupted) {
                stopPlayback();
            }

            if (sc.inputTranscription?.text) {
                appendTranscript("user", sc.inputTranscription.text);
            }

            if (sc.outputTranscription?.text) {
                appendTranscript("assistant", sc.outputTranscription.text);
            }

            if (sc.turnComplete) {
                currentUserMsgEl = null;
                currentAssistantMsgEl = null;
            }

            const parts = sc.modelTurn?.parts || [];
            for (const part of parts) {
                if (part.inlineData?.data) {
                    playPcm24k(part.inlineData.data);
                }
            }
        };

        ws.onerror = () => {
            hadError = true;
            if (isDirect) {
                setError(
                    accessToken
                        ? "انتهت صلاحية جلسة الاتصال أو تعذر الاتصال بـ Gemini — اضغط «ابدأ المحادثة» من جديد"
                        : "تعذر الاتصال بـ Gemini Live API — تأكد من صحة مفتاح الـ API وتفعيله"
                );
            } else {
                setError("تعذر الاتصال بالسيرفر — تأكد إنك فاتح الرابط http://127.0.0.1:8000 وإن السيرفر شغال");
            }
            setStatus("حصل خطأ في الاتصال", "error");
        };

        ws.onclose = (ev) => {
            if (!setupReady && !hadError) {
                hadError = true;
                setError(`انقطع الاتصال قبل التجهيز (code: ${ev.code}${ev.reason ? ", " + ev.reason : ""})`);
                setStatus("تعذر الاتصال بـ MathRex — حاول تاني", "error");
            }
            if (running || !setupReady) {
                stopConversation(hadError);
            }
        };

    } catch (err) {
        console.error(err);
        setError(err.message || String(err));
        setStatus("تعذر بدء المحادثة", "error");
        startBtn.disabled = false;
        voiceSelect.disabled = false;
    }
}

function stopConversation(keepError = false) {
    running = false;
    setupReady = false;
    isMuted = false;

    resetVisualizer();
    stopPlayback();

    if (micNode) {
        try { micNode.disconnect(); } catch (_) {}
        micNode = null;
    }
    if (micSource) {
        try { micSource.disconnect(); } catch (_) {}
        micSource = null;
    }
    if (micStream) {
        micStream.getTracks().forEach(t => t.stop());
        micStream = null;
    }
    if (ws) {
        try {
            if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
                ws.close();
            }
        } catch (_) {}
        ws = null;
    }
    if (audioContext) {
        audioContext.close().catch(() => {});
        audioContext = null;
        micAnalyser = null;
        outAnalyser = null;
        outGain = null;
    }

    currentUserMsgEl = null;
    currentAssistantMsgEl = null;

    startBtn.style.display = "inline-flex";
    startBtn.disabled = false;
    voiceSelect.disabled = false;
    muteBtn.style.display = "none";
    muteBtn.classList.remove("muted");
    muteBtn.textContent = "🔇 كتم الميكروفون";
    stopBtn.style.display = "none";
    clearImageFromLocalStorage();

    if (!keepError) {
        setStatus("انتهت المحادثة — اضغط «ابدأ المحادثة» في أي وقت");
    }
}

/* Image Upload & Clipboard Paste */
const IMAGE_STORAGE_KEY = "mathrex_active_image";

function saveImageToLocalStorage(imageObj) {
    if (!imageObj) return;
    try {
        localStorage.setItem(IMAGE_STORAGE_KEY, JSON.stringify({
            dataUrl: imageObj.dataUrl,
            name: imageObj.name,
            savedAt: Date.now()
        }));
    } catch (_) {}
}

function clearImageFromLocalStorage() {
    try { localStorage.removeItem(IMAGE_STORAGE_KEY); } catch (_) {}
}

clearImageFromLocalStorage();
window.addEventListener("beforeunload", clearImageFromLocalStorage);

function clearSelectedImage() {
    selectedImage = null;
    imageInput.value = "";
    imagePreviewBar.classList.remove("show");
    imagePreviewThumb.removeAttribute("src");
}

function compressImageToJpeg(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error("تعذر قراءة الصورة"));
        reader.onload = () => {
            const img = new Image();
            img.onerror = () => reject(new Error("ملف الصورة غير صالح"));
            img.onload = () => {
                const maxSide = 1280;
                let w = img.width;
                let h = img.height;
                if (w > maxSide || h > maxSide) {
                    if (w >= h) {
                        h = Math.round((h * maxSide) / w);
                        w = maxSide;
                    } else {
                        w = Math.round((w * maxSide) / h);
                        h = maxSide;
                    }
                }
                const canvas = document.createElement("canvas");
                canvas.width = w;
                canvas.height = h;
                const ctx = canvas.getContext("2d");
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(0, 0, w, h);
                ctx.drawImage(img, 0, 0, w, h);
                const dataUrl = canvas.toDataURL("image/jpeg", 0.88);
                const base64 = dataUrl.split(",")[1];
                resolve({ dataUrl, base64, mimeType: "image/jpeg", name: file.name || "صورة مسألة" });
            };
            img.src = reader.result;
        };
        reader.readAsDataURL(file);
    });
}

async function handleImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
        setError("من فضلك اختر ملف صورة صحيح (JPG / PNG / WebP)");
        return;
    }
    try {
        setError("");
        selectedImage = await compressImageToJpeg(file);
        imagePreviewThumb.src = selectedImage.dataUrl;
        imagePreviewName.textContent = selectedImage.name;
        imagePreviewBar.classList.add("show");
    } catch (err) {
        setError(err.message || "تعذر تجهيز الصورة");
    }
}

function appendUserMessageWithImage(text, imageObj) {
    if (transcriptEmpty) transcriptEmpty.style.display = "none";
    currentAssistantMsgEl = null;
    currentUserMsgEl = null;

    const div = document.createElement("div");
    div.className = "msg user";

    const label = document.createElement("span");
    label.className = "msg-label";
    label.textContent = imageObj ? "أنت 📷" : "أنت ⌨️";
    div.appendChild(label);

    if (imageObj) {
        const imgEl = document.createElement("img");
        imgEl.className = "msg-img";
        imgEl.src = imageObj.dataUrl;
        imgEl.alt = "صورة المسألة";
        div.appendChild(imgEl);
    }

    if (text) {
        const body = document.createElement("span");
        body.className = "msg-body";
        body.textContent = text;
        div.appendChild(body);
    }

    transcriptBox.appendChild(div);
    transcriptBox.scrollTop = transcriptBox.scrollHeight;
}

function dispatchClientTurn(text, imageObj) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;

    stopPlayback();
    const promptText = text || "حل المسألة أو السؤال اللي في الصورة دي واشرحلي الحل خطوة بخطوة بالعربي المصري.";
    appendUserMessageWithImage(text || (imageObj ? "حل المسألة في الصورة" : ""), imageObj);

    const parts = [];
    if (imageObj) {
        saveImageToLocalStorage(imageObj);
        parts.push({
            inlineData: {
                mimeType: imageObj.mimeType,
                data: imageObj.base64
            }
        });
    }
    parts.push({ text: promptText });

    ws.send(JSON.stringify({
        clientContent: {
            turns: [{ role: "user", parts }],
            turnComplete: true
        }
    }));
}

uploadBtn.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => {
    const file = imageInput.files && imageInput.files[0];
    if (file) handleImageFile(file);
});
removeImgBtn.addEventListener("click", clearSelectedImage);

window.addEventListener("paste", e => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
        if (item.type.startsWith("image/")) {
            const file = item.getAsFile();
            if (file) {
                handleImageFile(file);
                break;
            }
        }
    }
});

muteBtn.addEventListener("click", () => {
    if (!running) return;
    isMuted = !isMuted;
    muteBtn.classList.toggle("muted", isMuted);
    muteBtn.textContent = isMuted ? "🎙️ تشغيل الميكروفون" : "🔇 كتم الميكروفون";
    if (activeSources.length === 0) {
        setStatus(isMuted ? "الميكروفون مكتوم 🔇" : "أنا سامعك، اسألني في أي مسألة 🎙️", "listening");
    }
});

textForm.addEventListener("submit", e => {
    e.preventDefault();
    const q = textInput.value.trim();
    const img = selectedImage;
    if (!q && !img) return;

    textInput.value = "";
    clearSelectedImage();

    if (running && setupReady && ws && ws.readyState === WebSocket.OPEN) {
        dispatchClientTurn(q, img);
    } else {
        queuedTurn = { text: q, image: img };
        startConversation();
    }
});

startBtn.addEventListener("click", startConversation);
stopBtn.addEventListener("click", () => stopConversation(false));
orbCore.addEventListener("click", () => {
    if (running) stopConversation(false);
    else startConversation();
});

/* ============================================================================
   4. TAB 2: MATH SOLVER & GRAPHER
   ============================================================================ */

const solverForm = document.getElementById("solverForm");
const solverInput = document.getElementById("solverInput");
const solverOperation = document.getElementById("solverOperation");
const solveBtn = document.getElementById("solveBtn");
const plotBtn = document.getElementById("plotBtn");
const plotXMin = document.getElementById("plotXMin");
const plotXMax = document.getElementById("plotXMax");
const solverError = document.getElementById("solverError");
const solverResultCard = document.getElementById("solverResultCard");
const solverPlotCard = document.getElementById("solverPlotCard");

let lastSolvedExpression = "";

function showSolverError(msg) {
    if (!msg) {
        solverError.style.display = "none";
        solverError.textContent = "";
    } else {
        solverError.style.display = "block";
        solverError.textContent = msg;
    }
}

function normalizeSolverInputCase() {
    if (!solverInput) return;
    const val = solverInput.value;
    const lowered = val.toLowerCase();
    if (val !== lowered) {
        const start = solverInput.selectionStart;
        const end = solverInput.selectionEnd;
        solverInput.value = lowered;
        if (start !== null && end !== null) {
            solverInput.setSelectionRange(start, end);
        }
    }
}

if (solverInput) {
    solverInput.addEventListener("input", normalizeSolverInputCase);
}

async function handleSolve() {
    normalizeSolverInputCase();
    const expr = solverInput.value.trim().toLowerCase();
    if (!expr) {
        showSolverError("اكتب معادلة أو عبارة رياضية الأول (مثال: x^2 - 5x + 6 = 0)");
        return;
    }
    showSolverError("");
    solveBtn.disabled = true;
    solverResultCard.style.display = "block";
    solverResultCard.innerHTML = '<div class="loading-row"><span class="spinner"></span><span>جاري الحل والتحقق الرياضي بـ SymPy...</span></div>';

    try {
        const res = await fetch("/api/math/solve", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                expression: expr,
                operation: solverOperation.value || "auto",
                variable: "x"
            })
        });
        const data = await res.json();
        if (!res.ok || data.ok === false) {
            throw new Error(data.error || data.detail || "تعذر حل المسألة — تأكد من صياغة المعادلة.");
        }

        lastSolvedExpression = expr;
        renderSolveResult(data);
    } catch (err) {
        solverResultCard.style.display = "none";
        showSolverError(
            err.message.includes("Failed to fetch") || err.message.includes("Unexpected token")
                ? "ميزة حل المسائل بـ SymPy تحتاج تشغيل السيرفر المحلي (FastAPI: python main.py)."
                : err.message
        );
    } finally {
        solveBtn.disabled = false;
    }
}

function renderSolveResult(data) {
    const opLabels = {
        solve: "حل المعادلة (Solve)",
        simplify: "التبسيط (Simplify)",
        factor: "التحليل (Factor)",
        expand: "فك الأقواس (Expand)",
        derivative: "المشتقة (Derivative)",
        integral: "التكامل (Integral)",
        limit: "النهاية (Limit)",
        evaluate: "الحساب (Evaluate)"
    };
    const opName = opLabels[data.operation] || data.operation || "النتيجة";
    const steps = Array.isArray(data.steps_ar) ? data.steps_ar : [];

    let numericNote = "";
    if (data.numeric_value !== null && data.numeric_value !== undefined) {
        const formattedNum = Array.isArray(data.numeric_value)
            ? data.numeric_value.map(n => Number(n).toFixed(4).replace(/\.?0+$/, "")).join(" , ")
            : Number(data.numeric_value).toFixed(4).replace(/\.?0+$/, "");
        numericNote = `<div class="math-numeric-note">≈ ${escapeHtml(formattedNum)}</div>`;
    }

    solverResultCard.innerHTML = `
        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
            <span class="badge-pill verified">✓ تحقق رياضي مؤكد — SymPy</span>
            <span class="badge-pill purple">${escapeHtml(opName)}</span>
        </div>
        <div class="math-display-box">
            <div class="math-input-preview" id="solverInputKatex"></div>
            <div class="math-result-katex" id="solverResultKatex"></div>
            ${numericNote}
        </div>
        ${steps.length ? `
            <div style="font-size:13px; font-weight:800; color:var(--text-muted); margin-bottom:6px;">خطوات الحل بالعربي المصري:</div>
            <div class="steps-list">
                ${steps.map((s, idx) => `
                    <div class="step-card">
                        <span class="step-num">${idx + 1}</span>
                        <div>${renderRichMathHtml(s)}</div>
                    </div>
                `).join("")}
            </div>
        ` : ""}
        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:8px;">
            <button type="button" id="askExplainBtn" class="btn-gold" style="padding:9px 16px; font-size:13px; border-radius:12px;">
                🦖 اسأل MathRex يشرحها
            </button>
        </div>
        <div id="aiExplainContainer"></div>
    `;

    renderLatexInto(
        document.getElementById("solverInputKatex"),
        data.input_latex,
        data.input_clean || lastSolvedExpression,
        false
    );
    renderLatexInto(
        document.getElementById("solverResultKatex"),
        data.result_latex,
        data.result_text || "",
        true
    );

    const askExplainBtn = document.getElementById("askExplainBtn");
    if (askExplainBtn) {
        askExplainBtn.addEventListener("click", () => handleAskExplain(lastSolvedExpression, data));
    }
}

async function handleAskExplain(expr, solveData) {
    const container = document.getElementById("aiExplainContainer");
    const btn = document.getElementById("askExplainBtn");
    if (!container) return;

    if (btn) btn.disabled = true;
    container.innerHTML = '<div class="loading-row"><span class="spinner"></span><span>MathRex بيجهزلك شرح مبسط باللهجة المصرية...</span></div>';

    try {
        const res = await fetch("/api/ai/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question: `اشرحلي خطوة بخطوة باللهجة المصرية إزاي نحل المسألة دي: ${expr} (الناتج: ${solveData.result_text || ""})`,
                expression: expr,
                grade_level: getSelectedGrade()
            })
        });
        const data = await res.json();
        if (!res.ok || data.ok === false) {
            throw new Error(data.error || data.detail || "تعذر الحصول على الشرح.");
        }
        const answerText = data.answer || data.explanation || "تم التحقق من المسألة بنجاح!";
        const modeBadge = data.mode === "gemini"
            ? '<span class="badge-pill gold">✨ شرح MathRex AI</span>'
            : '<span class="badge-pill">🦖 شرح MathRex (الوضع السريع)</span>';

        container.innerHTML = `
            <div class="ai-explain-box">
                <div style="margin-bottom:8px;">${modeBadge}</div>
                <div>${renderRichMathHtml(answerText)}</div>
            </div>
        `;
    } catch (err) {
        container.innerHTML = `<div class="inline-error" style="margin-top:10px;">${escapeHtml(err.message)}</div>`;
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function handlePlot() {
    normalizeSolverInputCase();
    const expr = solverInput.value.trim().toLowerCase();
    if (!expr) {
        showSolverError("اكتب دالة أو معادلة في متغيرين عشان نرسمها (مثال: 2x + 5y = 10 أو x^2 - 5x + 6)");
        return;
    }
    const xMin = parseFloat(plotXMin.value);
    const xMax = parseFloat(plotXMax.value);
    const safeMin = Number.isFinite(xMin) ? xMin : -10;
    const safeMax = Number.isFinite(xMax) && xMax > safeMin ? xMax : safeMin + 20;

    showSolverError("");
    plotBtn.disabled = true;
    solverPlotCard.style.display = "block";
    solverPlotCard.innerHTML = '<div class="loading-row"><span class="spinner"></span><span>جاري رسم الدالة بدقة عالية...</span></div>';

    try {
        const res = await fetch("/api/math/plot", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                expression: expr,
                x_min: safeMin,
                x_max: safeMax,
                variable: "x"
            })
        });
        const data = await res.json();
        if (!res.ok || data.ok === false) {
            throw new Error(data.error || data.detail || "تعذر رسم الدالة — تأكد إنها دالة في x.");
        }

        const mime = data.mime_type || "image/png";
        const imgSrc = data.image_base64 ? `data:${mime};base64,${data.image_base64}` : (data.image_url || "");
        const roots = Array.isArray(data.roots) ? data.roots : [];
        const rootsText = roots.length
            ? roots.map(r => Number(r).toFixed(3).replace(/\.?0+$/, "")).join(" , ")
            : "لا توجد جذور حقيقية في هذا المدى";
        const yIntText = data.y_intercept !== null && data.y_intercept !== undefined
            ? Number(data.y_intercept).toFixed(3).replace(/\.?0+$/, "")
            : "غير معرّف عند x = 0";

        solverPlotCard.innerHTML = `
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
                <span class="badge-pill">📈 الرسم البياني للدالة</span>
                <span id="plotFormulaKatex" dir="ltr" style="font-size:15px; color:var(--cyan);"></span>
            </div>
            <div class="plot-img-wrap">
                <img src="${imgSrc}" alt="Function Plot">
            </div>
            <div class="plot-meta-row">
                <span class="badge-pill verified">الجذور (Roots): <span dir="ltr">${escapeHtml(rootsText)}</span></span>
                <span class="badge-pill gold">تقاطع الصادات (y-intercept): <span dir="ltr">${escapeHtml(yIntText)}</span></span>
            </div>
        `;
        const plotLatexRaw = data.latex || expr;
        const plotFormulaLatex = plotLatexRaw.includes("=") ? plotLatexRaw : `f(x) = ${plotLatexRaw}`;
        const plotFormulaFallback = plotLatexRaw.includes("=") ? expr : `f(x) = ${expr}`;
        renderLatexInto(document.getElementById("plotFormulaKatex"), plotFormulaLatex, plotFormulaFallback, false);
    } catch (err) {
        solverPlotCard.style.display = "none";
        showSolverError(
            err.message.includes("Failed to fetch") || err.message.includes("Unexpected token")
                ? "ميزة رسم الدوال تحتاج تشغيل السيرفر المحلي (FastAPI: python server.py)."
                : err.message
        );
    } finally {
        plotBtn.disabled = false;
    }
}

solverForm.addEventListener("submit", e => {
    e.preventDefault();
    handleSolve();
});

plotBtn.addEventListener("click", handlePlot);

document.querySelectorAll(".chip-btn").forEach(chip => {
    chip.addEventListener("click", () => {
        solverInput.value = chip.dataset.expr || "";
        if (chip.dataset.op) solverOperation.value = chip.dataset.op;
        if (chip.dataset.plot === "true") {
            handleSolve();
            handlePlot();
        } else {
            handleSolve();
        }
    });
});

})();
