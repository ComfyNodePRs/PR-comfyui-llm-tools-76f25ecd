import { app } from "/scripts/app.js";

/* ────────────────────────────────────────────────────────────────────────
   LLM Chat Widget – interactive chat panel embedded in a ComfyUI node.
   Uses SSE streaming so tokens appear live and generation is cancellable.
   Optionally supports Kokoro TTS and/or VibeVoice TTS (auto-detected at startup).
   ──────────────────────────────────────────────────────────────────────── */

const CSS = `
.llm-chat-root {
    display: flex;
    flex-direction: column;
    width: 100%;
    height: 100%;
    position: relative;
    font-family: system-ui, -apple-system, sans-serif;
    font-size: 13px;
    color: #ddd;
    background: #1a1a2e;
    border-radius: 6px;
    overflow: hidden;
}

/* ── messages area ────────────────────────────────────────────────────── */
.llm-chat-messages {
    flex: 1;
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-height: 200px;
}
.llm-chat-messages::-webkit-scrollbar { width: 6px; }
.llm-chat-messages::-webkit-scrollbar-thumb { background: #555; border-radius: 3px; }

.llm-msg {
    max-width: 85%;
    padding: 8px 12px;
    border-radius: 12px;
    line-height: 1.45;
    white-space: pre-wrap;
    word-break: break-word;
    position: relative;
}
.llm-msg-user {
    align-self: flex-end;
    background: #2d5aa0;
    border-bottom-right-radius: 4px;
}
.llm-msg-assistant {
    align-self: flex-start;
    background: #333;
    border-bottom-left-radius: 4px;
}
.llm-msg-system {
    align-self: center;
    background: #2a2a3e;
    font-style: italic;
    font-size: 11px;
    color: #999;
    padding: 4px 10px;
    border-radius: 8px;
}
.llm-msg-meta {
    font-size: 10px;
    color: #777;
    margin-top: 3px;
}

/* ── speak button on assistant bubbles (hidden until TTS detected) ──── */
.llm-speak-btn {
    position: absolute;
    top: 4px;
    right: 4px;
    background: none;
    border: none;
    color: #777;
    cursor: pointer;
    font-size: 14px;
    padding: 2px 4px;
    border-radius: 4px;
    opacity: 0.5;
    transition: opacity 0.15s, color 0.15s, background 0.15s;
    line-height: 1;
    display: none;
}
.llm-msg-assistant:hover .llm-speak-btn { opacity: 1; }
.llm-speak-btn:hover { color: #5cb8ff; background: rgba(255,255,255,0.08); }
.llm-speak-btn.speaking { opacity: 1; color: #ff8844; }

/* ── typing indicator ─────────────────────────────────────────────────── */
.llm-typing {
    align-self: flex-start;
    padding: 8px 16px;
    background: #333;
    border-radius: 12px;
    border-bottom-left-radius: 4px;
    display: none;
}
.llm-typing span {
    display: inline-block;
    width: 6px; height: 6px;
    margin: 0 1px;
    background: #888;
    border-radius: 50%;
    animation: llm-bounce 1.2s infinite;
}
.llm-typing span:nth-child(2) { animation-delay: 0.2s; }
.llm-typing span:nth-child(3) { animation-delay: 0.4s; }
@keyframes llm-bounce {
    0%, 60%, 100% { transform: translateY(0); }
    30% { transform: translateY(-6px); }
}

/* ── input area ───────────────────────────────────────────────────────── */
.llm-chat-input-area {
    display: flex;
    gap: 4px;
    padding: 6px 8px;
    background: #16162a;
    border-top: 1px solid #333;
}
.llm-chat-input {
    flex: 1;
    background: #222;
    border: 1px solid #444;
    border-radius: 6px;
    color: #eee;
    padding: 8px 10px;
    font-size: 13px;
    font-family: inherit;
    resize: none;
    min-height: 36px;
    max-height: 100px;
    outline: none;
}
.llm-chat-input:focus { border-color: #5588cc; }
.llm-chat-input::placeholder { color: #666; }

.llm-chat-btn {
    background: #2d5aa0;
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 0 14px;
    font-size: 13px;
    cursor: pointer;
    white-space: nowrap;
    min-width: 54px;
}
.llm-chat-btn:hover { background: #3a6dbb; }
.llm-chat-btn:disabled { background: #444; cursor: default; }

.llm-chat-btn-stop {
    background: #a03030;
}
.llm-chat-btn-stop:hover { background: #c04040; }

/* ── toolbar ──────────────────────────────────────────────────────────── */
.llm-chat-toolbar {
    display: flex;
    gap: 4px;
    padding: 4px 8px;
    background: #16162a;
    border-top: 1px solid #333;
    flex-wrap: wrap;
    align-items: center;
}
.llm-chat-toolbar button {
    background: #2a2a3e;
    color: #aaa;
    border: 1px solid #444;
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
    cursor: pointer;
}
.llm-chat-toolbar button:hover { background: #3a3a55; color: #ddd; }

.llm-chat-toolbar select {
    background: #2a2a3e;
    color: #aaa;
    border: 1px solid #444;
    border-radius: 4px;
    padding: 2px 4px;
    font-size: 11px;
    cursor: pointer;
    outline: none;
    max-width: 110px;
}
.llm-chat-toolbar select:hover { background: #3a3a55; color: #ddd; }

.llm-chat-toolbar .llm-tts-label {
    color: #666;
    font-size: 10px;
    margin-left: 4px;
}

.llm-chat-toolbar input[type="number"] {
    background: #2a2a3e;
    color: #aaa;
    border: 1px solid #444;
    border-radius: 4px;
    padding: 2px 4px;
    font-size: 11px;
    outline: none;
    width: 48px;
    text-align: center;
    -moz-appearance: textfield;
}
.llm-chat-toolbar input[type="number"]::-webkit-inner-spin-button,
.llm-chat-toolbar input[type="number"]::-webkit-outer-spin-button {
    opacity: 1;
    height: 16px;
}
.llm-chat-toolbar input[type="number"]:hover { background: #3a3a55; color: #ddd; }
.llm-chat-toolbar input[type="number"]:focus { border-color: #5588cc; }

/* ── VibeVoice settings modal ────────────────────────────────────────── */
.llm-vv-settings-btn {
    background: #2a3a4e !important;
    border-color: #556 !important;
    font-size: 11px;
}
.llm-vv-settings-btn:hover { background: #3a4a5e !important; color: #8cf !important; }

.llm-vv-modal-overlay {
    position: absolute;
    inset: 0;
    background: rgba(0,0,0,0.55);
    z-index: 100;
    display: flex;
    align-items: center;
    justify-content: center;
}
.llm-vv-modal {
    background: #1e1e34;
    border: 1px solid #555;
    border-radius: 10px;
    padding: 16px 20px;
    min-width: 280px;
    max-width: 340px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
}
.llm-vv-modal h3 {
    margin: 0 0 12px 0;
    font-size: 14px;
    color: #aad;
    font-weight: 600;
    border-bottom: 1px solid #333;
    padding-bottom: 8px;
}
.llm-vv-modal-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
    gap: 8px;
}
.llm-vv-modal-row label {
    color: #999;
    font-size: 11px;
    min-width: 80px;
    flex-shrink: 0;
}
.llm-vv-modal-row select,
.llm-vv-modal-row input[type="number"] {
    flex: 1;
    background: #2a2a3e;
    color: #ccc;
    border: 1px solid #444;
    border-radius: 4px;
    padding: 4px 6px;
    font-size: 12px;
    outline: none;
    min-width: 0;
}
.llm-vv-modal-row select { max-width: 170px; }
.llm-vv-modal-row input[type="number"] { width: 70px; text-align: center; }
.llm-vv-modal-row select:focus,
.llm-vv-modal-row input:focus { border-color: #5588cc; }
.llm-vv-modal-row select:hover,
.llm-vv-modal-row input:hover { background: #333350; }

.llm-vv-modal-hint {
    font-size: 9px;
    color: #666;
    margin-top: -6px;
    margin-bottom: 8px;
    padding-left: 88px;
}
.llm-vv-modal-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid #333;
}
.llm-vv-modal-actions button {
    background: #2a2a3e;
    color: #aaa;
    border: 1px solid #444;
    border-radius: 4px;
    padding: 5px 14px;
    font-size: 11px;
    cursor: pointer;
}
.llm-vv-modal-actions button:hover { background: #3a3a55; color: #ddd; }
.llm-vv-modal-actions button.primary {
    background: #2d5aa0;
    color: #fff;
    border-color: #3a6dbb;
}
.llm-vv-modal-actions button.primary:hover { background: #3a6dbb; }
`;

// inject CSS once
if (!document.getElementById("llm-chat-css")) {
    const style = document.createElement("style");
    style.id = "llm-chat-css";
    style.textContent = CSS;
    document.head.appendChild(style);
}


function createChatWidget(node) {
    // ── state ────────────────────────────────────────────────────────────
    let messages = [];          // {role, content, meta?}
    let busy = false;
    let abortController = null; // for cancelling fetch
    let currentAudio = null;    // currently playing Audio object
    let currentSpeakBtn = null; // speak button that's currently active
    let ttsAvailable = false;   // set to true after at least one TTS server probe succeeds
    let kokoroAvailable  = false;
    let vibevoiceAvailable = false;

    // ── TTS sentence queue state ─────────────────────────────────────────
    // sentenceQueue: array of sentence strings waiting to be fetched/played
    // ttsRunning: true while the queue drain loop is active
    // sentenceBuf: accumulates streamed tokens until a sentence boundary
    let sentenceQueue  = [];
    let ttsRunning     = false;
    let sentenceBuf    = "";
    // generation session id — incremented on each new send() so a stale
    // queue drain from a previous turn stops itself.
    let ttsSessionId   = 0;

    // ── Streaming TTS state ───────────────────────────────────────────────
    let _streamAudioCtx = null;   // shared AudioContext for streaming playback
    let _streamAbort    = null;   // AbortController for in-flight streaming fetch

    // ── DOM ──────────────────────────────────────────────────────────────
    const root = document.createElement("div");
    root.className = "llm-chat-root";

    const msgArea = document.createElement("div");
    msgArea.className = "llm-chat-messages";

    const typing = document.createElement("div");
    typing.className = "llm-typing";
    typing.innerHTML = "<span></span><span></span><span></span>";
    msgArea.appendChild(typing);

    const inputArea = document.createElement("div");
    inputArea.className = "llm-chat-input-area";

    const inputBox = document.createElement("textarea");
    inputBox.className = "llm-chat-input";
    inputBox.placeholder = "Type a message\u2026 (Shift+Enter for newline)";
    inputBox.rows = 1;

    const sendBtn = document.createElement("button");
    sendBtn.className = "llm-chat-btn";
    sendBtn.textContent = "Send";

    inputArea.appendChild(inputBox);
    inputArea.appendChild(sendBtn);

    const toolbar = document.createElement("div");
    toolbar.className = "llm-chat-toolbar";

    const clearBtn = document.createElement("button");
    clearBtn.textContent = "Clear chat";
    const unloadBtn = document.createElement("button");
    unloadBtn.textContent = "Unload model";

    // ── localStorage keys ────────────────────────────────────────────────
    const LS_VOICE   = "llm_chat_tts_voice";
    const LS_RVC     = "llm_chat_rvc_model";
    const LS_MODE    = "llm_chat_tts_mode";
    const LS_SPEED   = "llm_chat_tts_speed";
    const LS_PITCH   = "llm_chat_rvc_pitch";
    const LS_ENGINE  = "llm_chat_tts_engine";   // "kokoro" | "vibevoice"
    const LS_VVMODEL = "llm_chat_vv_model";     // VibeVoice model name
    const LS_VVVOICE = "llm_chat_vv_voice";     // VibeVoice voice .pt
    const LS_VVCFG   = "llm_chat_vv_cfg";       // cfg_scale
    const LS_VVSEED  = "llm_chat_vv_seed";      // seed
    const LS_VVSTEPS = "llm_chat_vv_steps";     // inference_steps

    // TTS controls (hidden until detected)
    const ttsLabel = document.createElement("span");
    ttsLabel.className = "llm-tts-label";
    ttsLabel.textContent = "TTS:";
    ttsLabel.style.display = "none";

    // TTS mode selector
    const ttsModeSelect = document.createElement("select");
    ttsModeSelect.title = "TTS playback mode";
    ttsModeSelect.style.display = "none";
    for (const [val, label] of [["off", "Off"], ["sentence", "Sentence"], ["full", "Full"]]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = label;
        if (val === "sentence") opt.selected = true;
        ttsModeSelect.appendChild(opt);
    }
    // Restore saved mode
    const savedMode = localStorage.getItem(LS_MODE);
    if (savedMode) ttsModeSelect.value = savedMode;
    ttsModeSelect.addEventListener("change", () => {
        localStorage.setItem(LS_MODE, ttsModeSelect.value);
    });

    // ── TTS engine selector ──────────────────────────────────────────────
    const engineSelect = document.createElement("select");
    engineSelect.title = "TTS engine";
    engineSelect.style.display = "none";
    for (const [val, label] of [["kokoro", "Kokoro"], ["vibevoice", "VibeVoice"]]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = label;
        engineSelect.appendChild(opt);
    }
    const savedEngine = localStorage.getItem(LS_ENGINE) || "kokoro";
    engineSelect.value = savedEngine;
    engineSelect.addEventListener("change", () => {
        localStorage.setItem(LS_ENGINE, engineSelect.value);
        _applyEngineVisibility();
    });

    // ── VibeVoice model selector ─────────────────────────────────────────
    const vvModelSelect = document.createElement("select");
    vvModelSelect.title = "VibeVoice model";
    vvModelSelect.style.display = "none";
    // Placeholder populated after probe
    const savedVvModel = localStorage.getItem(LS_VVMODEL) || "vibevoice-1.5B";
    vvModelSelect.addEventListener("change", () => {
        localStorage.setItem(LS_VVMODEL, vvModelSelect.value);
    });

    // ── VibeVoice settings button + modal ──────────────────────────────
    const vvSettingsBtn = document.createElement("button");
    vvSettingsBtn.className = "llm-vv-settings-btn";
    vvSettingsBtn.textContent = "\u2699 VV";
    vvSettingsBtn.title = "VibeVoice settings";
    vvSettingsBtn.style.display = "none";

    // -- modal elements (created once, toggled) --
    const vvModalOverlay = document.createElement("div");
    vvModalOverlay.className = "llm-vv-modal-overlay";
    vvModalOverlay.style.display = "none";

    const vvModal = document.createElement("div");
    vvModal.className = "llm-vv-modal";

    const vvTitle = document.createElement("h3");
    vvTitle.textContent = "VibeVoice Settings";
    vvModal.appendChild(vvTitle);

    // Voice selector
    const vvVoiceRow = document.createElement("div");
    vvVoiceRow.className = "llm-vv-modal-row";
    const vvVoiceLbl = document.createElement("label");
    vvVoiceLbl.textContent = "Voice";
    const vvVoiceSelect = document.createElement("select");
    vvVoiceSelect.title = "Voice prompt (.pt file)";
    // Will be populated during server probe
    vvVoiceRow.appendChild(vvVoiceLbl);
    vvVoiceRow.appendChild(vvVoiceSelect);
    vvModal.appendChild(vvVoiceRow);

    // CFG scale
    const vvCfgRow = document.createElement("div");
    vvCfgRow.className = "llm-vv-modal-row";
    const vvCfgLbl = document.createElement("label");
    vvCfgLbl.textContent = "CFG Scale";
    const vvCfgInput = document.createElement("input");
    vvCfgInput.type = "number";
    vvCfgInput.min = "0.5";
    vvCfgInput.max = "20";
    vvCfgInput.step = "0.5";
    vvCfgInput.value = localStorage.getItem(LS_VVCFG) || "1.5";
    vvCfgInput.title = "Classifier-free guidance (higher = more adherence to text)";
    vvCfgRow.appendChild(vvCfgLbl);
    vvCfgRow.appendChild(vvCfgInput);
    vvModal.appendChild(vvCfgRow);
    const vvCfgHint = document.createElement("div");
    vvCfgHint.className = "llm-vv-modal-hint";
    vvCfgHint.textContent = "1.5 = default. Higher = more text-faithful, lower = more natural";
    vvModal.appendChild(vvCfgHint);

    // Inference steps
    const vvStepsRow = document.createElement("div");
    vvStepsRow.className = "llm-vv-modal-row";
    const vvStepsLbl = document.createElement("label");
    vvStepsLbl.textContent = "Steps";
    const vvStepsInput = document.createElement("input");
    vvStepsInput.type = "number";
    vvStepsInput.min = "1";
    vvStepsInput.max = "50";
    vvStepsInput.step = "1";
    vvStepsInput.value = localStorage.getItem(LS_VVSTEPS) || "10";
    vvStepsInput.title = "Diffusion steps per speech token (more = better quality, slower)";
    vvStepsRow.appendChild(vvStepsLbl);
    vvStepsRow.appendChild(vvStepsInput);
    vvModal.appendChild(vvStepsRow);
    const vvStepsHint = document.createElement("div");
    vvStepsHint.className = "llm-vv-modal-hint";
    vvStepsHint.textContent = "5 = fast draft, 10 = balanced, 20 = high quality";
    vvModal.appendChild(vvStepsHint);

    // Seed
    const vvSeedRow = document.createElement("div");
    vvSeedRow.className = "llm-vv-modal-row";
    const vvSeedLbl = document.createElement("label");
    vvSeedLbl.textContent = "Seed";
    const vvSeedInput = document.createElement("input");
    vvSeedInput.type = "number";
    vvSeedInput.min = "0";
    vvSeedInput.max = "999999";
    vvSeedInput.step = "1";
    vvSeedInput.value = localStorage.getItem(LS_VVSEED) || "42";
    vvSeedInput.title = "Random seed for reproducibility (same seed = same output)";
    vvSeedRow.appendChild(vvSeedLbl);
    vvSeedRow.appendChild(vvSeedInput);
    vvModal.appendChild(vvSeedRow);

    // Actions
    const vvActions = document.createElement("div");
    vvActions.className = "llm-vv-modal-actions";
    const vvCloseBtn = document.createElement("button");
    vvCloseBtn.textContent = "Close";
    const vvSaveBtn = document.createElement("button");
    vvSaveBtn.textContent = "Save";
    vvSaveBtn.className = "primary";
    vvActions.appendChild(vvCloseBtn);
    vvActions.appendChild(vvSaveBtn);
    vvModal.appendChild(vvActions);

    vvModalOverlay.appendChild(vvModal);

    // Prevent ComfyUI graph events inside modal
    for (const ev of ["keydown", "keyup", "keypress", "mousedown", "mouseup", "click"]) {
        vvModal.addEventListener(ev, (e) => e.stopPropagation());
    }

    function _showVVModal() { vvModalOverlay.style.display = "flex"; }
    function _hideVVModal() { vvModalOverlay.style.display = "none"; }

    function _saveVVSettings() {
        localStorage.setItem(LS_VVVOICE, vvVoiceSelect.value);
        // clamp cfg
        let cfg = parseFloat(vvCfgInput.value);
        if (isNaN(cfg)) cfg = 1.5;
        cfg = Math.max(0.5, Math.min(20, cfg));
        vvCfgInput.value = cfg;
        localStorage.setItem(LS_VVCFG, String(cfg));
        // clamp steps
        let steps = parseInt(vvStepsInput.value, 10);
        if (isNaN(steps)) steps = 10;
        steps = Math.max(1, Math.min(50, steps));
        vvStepsInput.value = steps;
        localStorage.setItem(LS_VVSTEPS, String(steps));
        // clamp seed
        let seed = parseInt(vvSeedInput.value, 10);
        if (isNaN(seed)) seed = 42;
        seed = Math.max(0, Math.min(999999, seed));
        vvSeedInput.value = seed;
        localStorage.setItem(LS_VVSEED, String(seed));
        _hideVVModal();
    }

    vvSettingsBtn.addEventListener("click", _showVVModal);
    vvCloseBtn.addEventListener("click", _hideVVModal);
    vvSaveBtn.addEventListener("click", _saveVVSettings);
    vvModalOverlay.addEventListener("click", (e) => {
        if (e.target === vvModalOverlay) _hideVVModal();
    });

    // ── Base voice selector (Kokoro voices) ─────────────────────────────
    const voiceSelect = document.createElement("select");
    voiceSelect.title = "Base voice (Kokoro TTS)";
    voiceSelect.style.display = "none";

    const kokoroVoiceGroups = {
        "American F": ["af_heart", "af_bella", "af_nicole", "af_nova", "af_sarah", "af_sky", "af_alloy", "af_aoede", "af_jessica", "af_kore", "af_river"],
        "American M": ["am_adam", "am_echo", "am_eric", "am_liam", "am_michael", "am_onyx", "am_puck", "am_fenrir", "am_santa"],
        "British F": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily"],
        "British M": ["bm_daniel", "bm_fable", "bm_george", "bm_lewis"],
        "Japanese": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"],
        "Chinese": ["zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"],
        "Other": ["ef_dora", "em_alex", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "if_sara", "im_nicola", "pf_dora", "pm_alex"],
    };
    for (const [group, voices] of Object.entries(kokoroVoiceGroups)) {
        const optgroup = document.createElement("optgroup");
        optgroup.label = group;
        for (const v of voices) {
            const opt = document.createElement("option");
            opt.value = v;
            opt.textContent = v;
            optgroup.appendChild(opt);
        }
        voiceSelect.appendChild(optgroup);
    }

    // Restore saved base voice
    const savedVoice = localStorage.getItem(LS_VOICE) || "af_heart";
    voiceSelect.addEventListener("change", () => {
        localStorage.setItem(LS_VOICE, voiceSelect.value);
    });

    // ── RVC model selector (separate from base voice) ───────────────────
    const rvcLabel = document.createElement("span");
    rvcLabel.className = "llm-tts-label";
    rvcLabel.textContent = "RVC:";
    rvcLabel.style.display = "none";

    const rvcSelect = document.createElement("select");
    rvcSelect.title = "RVC voice model (applies on top of base voice)";
    rvcSelect.style.display = "none";

    // "None" option (no RVC processing)
    const rvcNoneOpt = document.createElement("option");
    rvcNoneOpt.value = "";
    rvcNoneOpt.textContent = "None";
    rvcSelect.appendChild(rvcNoneOpt);

    // Restore saved RVC model
    const savedRvc = localStorage.getItem(LS_RVC) || "";
    rvcSelect.addEventListener("change", () => {
        localStorage.setItem(LS_RVC, rvcSelect.value);
    });

    // ── TTS speed control ────────────────────────────────────────────────
    const speedLabel = document.createElement("span");
    speedLabel.className = "llm-tts-label";
    speedLabel.textContent = "Speed:";
    speedLabel.style.display = "none";

    const speedInput = document.createElement("input");
    speedInput.type = "number";
    speedInput.min = "0.5";
    speedInput.max = "2.0";
    speedInput.step = "0.1";
    speedInput.value = localStorage.getItem(LS_SPEED) || "1.0";
    speedInput.title = "TTS playback speed (0.5 – 2.0)";
    speedInput.style.display = "none";
    speedInput.addEventListener("change", () => {
        let v = parseFloat(speedInput.value);
        if (isNaN(v)) v = 1.0;
        v = Math.max(0.5, Math.min(2.0, Math.round(v * 10) / 10));
        speedInput.value = v.toFixed(1);
        localStorage.setItem(LS_SPEED, speedInput.value);
    });
    // Prevent graph shortcuts while focused on input
    speedInput.addEventListener("keydown",  (e) => { e.stopPropagation(); });
    speedInput.addEventListener("keyup",    (e) => { e.stopPropagation(); });
    speedInput.addEventListener("keypress", (e) => { e.stopPropagation(); });

    // ── RVC pitch control ────────────────────────────────────────────────
    const pitchLabel = document.createElement("span");
    pitchLabel.className = "llm-tts-label";
    pitchLabel.textContent = "Pitch:";
    pitchLabel.style.display = "none";

    const pitchInput = document.createElement("input");
    pitchInput.type = "number";
    pitchInput.min = "-24";
    pitchInput.max = "24";
    pitchInput.step = "1";
    pitchInput.value = localStorage.getItem(LS_PITCH) || "0";
    pitchInput.title = "RVC pitch shift in semitones (-24 to +24)";
    pitchInput.style.display = "none";
    pitchInput.addEventListener("change", () => {
        let v = parseInt(pitchInput.value, 10);
        if (isNaN(v)) v = 0;
        v = Math.max(-24, Math.min(24, v));
        pitchInput.value = v;
        localStorage.setItem(LS_PITCH, pitchInput.value);
    });
    // Prevent graph shortcuts while focused on input
    pitchInput.addEventListener("keydown",  (e) => { e.stopPropagation(); });
    pitchInput.addEventListener("keyup",    (e) => { e.stopPropagation(); });
    pitchInput.addEventListener("keypress", (e) => { e.stopPropagation(); });

    toolbar.appendChild(clearBtn);
    toolbar.appendChild(unloadBtn);
    toolbar.appendChild(ttsLabel);
    toolbar.appendChild(ttsModeSelect);
    toolbar.appendChild(engineSelect);
    toolbar.appendChild(voiceSelect);      // Kokoro voice (shown when engine=kokoro)
    toolbar.appendChild(vvModelSelect);   // VibeVoice model (shown when engine=vibevoice)
    toolbar.appendChild(vvSettingsBtn);    // VibeVoice settings gear (shown when engine=vibevoice)
    toolbar.appendChild(rvcLabel);
    toolbar.appendChild(rvcSelect);
    toolbar.appendChild(speedLabel);
    toolbar.appendChild(speedInput);
    toolbar.appendChild(pitchLabel);
    toolbar.appendChild(pitchInput);

    root.appendChild(msgArea);
    root.appendChild(inputArea);
    root.appendChild(toolbar);
    root.appendChild(vvModalOverlay);  // modal overlay lives inside the widget root

    // ── Helper: show/hide Kokoro vs VibeVoice controls based on engine ────
    function _applyEngineVisibility() {
        const isVV = engineSelect.value === "vibevoice";
        voiceSelect.style.display    = (!isVV && kokoroAvailable)    ? "" : "none";
        vvModelSelect.style.display  = (isVV  && vibevoiceAvailable) ? "" : "none";
        vvSettingsBtn.style.display  = (isVV  && vibevoiceAvailable) ? "" : "none";
    }

    // ── Shared setup once at least one TTS engine is available ───────────
    function _onFirstTTSAvailable() {
        if (ttsAvailable) return; // already done
        ttsAvailable = true;
        ttsLabel.style.display    = "";
        ttsModeSelect.style.display = "";
        speedLabel.style.display  = "";
        speedInput.style.display  = "";
        msgArea.querySelectorAll(".llm-speak-btn").forEach(b => b.style.display = "");
    }

    // ── Populate RVC models (shared between both engines) ─────────────────
    function _populateRvcModels(rvcModels) {
        if (!rvcModels || rvcModels.length === 0) return;
        // Avoid duplicates if both engines return the same list
        const existing = new Set(Array.from(rvcSelect.options).map(o => o.value));
        for (const stem of rvcModels) {
            if (!existing.has(stem)) {
                const opt = document.createElement("option");
                opt.value = stem;
                opt.textContent = stem;
                rvcSelect.appendChild(opt);
                existing.add(stem);
            }
        }
        rvcLabel.style.display  = "";
        rvcSelect.style.display = "";
        pitchLabel.style.display = "";
        pitchInput.style.display = "";
        // Restore saved RVC model
        const allRvcValues = Array.from(rvcSelect.options).map(o => o.value);
        if (allRvcValues.includes(savedRvc)) rvcSelect.value = savedRvc;
        else rvcSelect.value = "";
    }

    // ── Probe Kokoro TTS ──────────────────────────────────────────────────
    fetch("/kokoro_tts/voices").then(r => {
        if (!r.ok) {
            console.log("[LLM-Chat] Kokoro TTS not available (server returned " + r.status + ")");
            return null;
        }
        return r.json();
    }).then(data => {
        if (!data) return;
        kokoroAvailable = true;
        _onFirstTTSAvailable();

        // Show engine selector (may already be visible if VibeVoice loaded first)
        engineSelect.style.display = "";

        // Restore saved base voice
        const allVoiceValues = Array.from(voiceSelect.options).map(o => o.value);
        voiceSelect.value = allVoiceValues.includes(savedVoice) ? savedVoice : "af_heart";

        _populateRvcModels(data.rvc_models || []);
        _applyEngineVisibility();

        const rvcNote = (data.rvc_models || []).length > 0
            ? ` + ${data.rvc_models.length} RVC model(s)` : "";
        console.log("[LLM-Chat] Kokoro TTS detected" + rvcNote);
    }).catch(() => {
        console.log("[LLM-Chat] Kokoro TTS not available (endpoint not found)");
    });

    // ── Probe VibeVoice TTS ───────────────────────────────────────────────
    fetch("/vibevoice_tts/voices").then(r => {
        if (!r.ok) {
            console.log("[LLM-Chat] VibeVoice TTS not available (server returned " + r.status + ")");
            return null;
        }
        return r.json();
    }).then(data => {
        if (!data) return;
        vibevoiceAvailable = true;
        _onFirstTTSAvailable();

        // Show engine selector
        engineSelect.style.display = "";

        // Populate VibeVoice model dropdown
        const models = data.models || [];
        for (const m of models) {
            const opt = document.createElement("option");
            opt.value = m.name;
            // Show local badge and size
            const localTag = m.local ? "" : " (download)";
            opt.textContent = `${m.name}${localTag}`;
            opt.title = `${m.description} — ${m.size}`;
            vvModelSelect.appendChild(opt);
        }
        // Restore saved model or pick the first available
        const allVvValues = Array.from(vvModelSelect.options).map(o => o.value);
        if (allVvValues.includes(savedVvModel)) vvModelSelect.value = savedVvModel;
        else if (allVvValues.length > 0) vvModelSelect.value = allVvValues[0];

        // Populate voice dropdown in settings modal
        const voices = data.voices || [];
        const savedVvVoice = localStorage.getItem(LS_VVVOICE) || "en-Carter_man";
        vvVoiceSelect.innerHTML = "";  // clear any previous
        for (const v of voices) {
            const opt = document.createElement("option");
            opt.value = v;
            opt.textContent = v;
            vvVoiceSelect.appendChild(opt);
        }
        // Restore saved voice or pick the first available
        const allVvVoices = voices;
        if (allVvVoices.includes(savedVvVoice)) vvVoiceSelect.value = savedVvVoice;
        else if (allVvVoices.length > 0) vvVoiceSelect.value = allVvVoices[0];

        // If no Kokoro but VibeVoice present, default to VibeVoice
        if (!kokoroAvailable && engineSelect.value === "kokoro") {
            engineSelect.value = "vibevoice";
            localStorage.setItem(LS_ENGINE, "vibevoice");
        }

        _populateRvcModels(data.rvc_models || []);
        _applyEngineVisibility();

        console.log(`[LLM-Chat] VibeVoice TTS detected (${models.length} model(s), ${voices.length} voice(s))`);
    }).catch(() => {
        console.log("[LLM-Chat] VibeVoice TTS not available (endpoint not found)");
    });

    // ── helpers ──────────────────────────────────────────────────────────

    function getWidgetValue(name) {
        const w = node.widgets?.find(w => w.name === name);
        return w ? w.value : undefined;
    }

    /** Check if the user has scrolled near the bottom (within 60px). */
    function isNearBottom() {
        return msgArea.scrollHeight - msgArea.scrollTop - msgArea.clientHeight < 60;
    }

    /** Only auto-scroll if the user hasn't scrolled up to read history. */
    function scrollToBottom(force) {
        if (force || isNearBottom()) {
            requestAnimationFrame(() => {
                msgArea.scrollTop = msgArea.scrollHeight;
            });
        }
    }

    /** Create a bubble element and insert it before the typing indicator.
     *  force=true scrolls even if user scrolled up. */
    function appendBubble(role, content, meta, force) {
        const div = document.createElement("div");
        div.className = `llm-msg llm-msg-${role}`;
        // Always create an explicit text node so childNodes[0] is stable
        // for streaming updates (textContent="" wouldn't create one).
        const textNode = document.createTextNode(content);
        div.appendChild(textNode);

        // Add speak button to assistant bubbles (hidden until TTS detected)
        if (role === "assistant") {
            const speakBtn = document.createElement("button");
            speakBtn.className = "llm-speak-btn";
            speakBtn.innerHTML = "\u{1F50A}";  // speaker emoji
            speakBtn.title = "Speak this message";
            if (ttsAvailable) speakBtn.style.display = "";
            speakBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                // Always speak the full bubble text regardless of mode
                const textContent = div.childNodes[0]?.textContent || div.textContent;
                speakText(textContent, speakBtn);
            });
            div.appendChild(speakBtn);
        }

        if (meta) {
            const m = document.createElement("div");
            m.className = "llm-msg-meta";
            m.textContent = meta;
            div.appendChild(m);
        }
        msgArea.insertBefore(div, typing);
        scrollToBottom(force);
        return div;
    }

    /** Re-render all saved messages (used after clear). */
    function renderAllMessages() {
        Array.from(msgArea.children).forEach(c => {
            if (c !== typing) msgArea.removeChild(c);
        });
        messages.forEach(m => appendBubble(m.role, m.content, m.meta || ""));
    }

    function setUIBusy(isBusy) {
        busy = isBusy;
        if (isBusy) {
            sendBtn.textContent = "Stop";
            sendBtn.classList.add("llm-chat-btn-stop");
            typing.style.display = "block";
        } else {
            sendBtn.textContent = "Send";
            sendBtn.classList.remove("llm-chat-btn-stop");
            sendBtn.disabled = false;
            typing.style.display = "none";
        }
        scrollToBottom();
    }

    // ── voice / language resolution ──────────────────────────────────────

    /**
     * Returns { engine, kokoroVoice, vvModel, rvcModel, langCode }.
     * engine: "kokoro" | "vibevoice"
     */
    function resolveVoice() {
        const engine      = engineSelect.value || "kokoro";
        const kokoroVoice = voiceSelect.value  || "af_heart";
        const vvModel     = vvModelSelect.value || "vibevoice-1.5B";
        const rvcModel    = rvcSelect.value     || "";
        return { engine, kokoroVoice, vvModel, rvcModel, langCode: getLangCode(kokoroVoice) };
    }

    function getLangCode(voice) {
        const prefix = voice.substring(0, 2);
        const langMap = {
            af: "en-us", am: "en-us",
            bf: "en-gb", bm: "en-gb",
            jf: "ja",    jm: "ja",
            zf: "cmn",   zm: "cmn",
            ef: "es",    em: "es",
            ff: "fr-fr",
            hf: "hi",    hm: "hi",
            pf: "pt-br", pm: "pt-br",
        };
        if (voice.startsWith("if_") || voice.startsWith("im_")) return "it";
        return langMap[prefix] || "en-us";
    }

    /** Fetch a WAV blob for the given text from the active TTS engine. */
    async function fetchTTSBlob(text) {
        const { engine, kokoroVoice, vvModel, rvcModel, langCode } = resolveVoice();
        const speed = parseFloat(speedInput.value) || 1.0;
        const pitch = parseInt(pitchInput.value, 10) || 0;

        let endpoint, body;

        if (engine === "vibevoice") {
            endpoint = "/vibevoice_tts/speak";
            body = {
                text:             text.trim(),
                model:            vvModel,
                voice:            vvVoiceSelect.value || "en-Carter_man",
                cfg_scale:        parseFloat(localStorage.getItem(LS_VVCFG) || "1.5"),
                seed:             parseInt(localStorage.getItem(LS_VVSEED) || "42", 10),
                inference_steps:  parseInt(localStorage.getItem(LS_VVSTEPS) || "10", 10),
            };
        } else {
            endpoint = "/kokoro_tts/speak";
            body = {
                text:     text.trim(),
                voice:    kokoroVoice,
                language: langCode,
                speed:    speed,
            };
        }

        if (rvcModel) {
            body.rvc_model = rvcModel;
            body.rvc_pitch = pitch;
        }

        const resp = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ error: "TTS failed" }));
            throw new Error(err.error || `HTTP ${resp.status}`);
        }
        return resp.blob();
    }

    /** Play a blob URL, resolve when playback ends. */
    function playBlob(blob) {
        return new Promise((resolve, reject) => {
            const url = URL.createObjectURL(blob);
            const audio = new Audio(url);
            currentAudio = audio;
            audio.addEventListener("ended", () => { URL.revokeObjectURL(url); currentAudio = null; resolve(); });
            audio.addEventListener("error", () => { URL.revokeObjectURL(url); currentAudio = null; reject(new Error("audio playback error")); });
            audio.play().catch(reject);
        });
    }

    // ── Streaming TTS (VibeVoice) ────────────────────────────────────────

    /** Check whether the browser supports streaming playback. */
    function canStreamTTS() {
        return typeof ReadableStream !== "undefined" &&
               typeof AudioContext !== "undefined";
    }

    /**
     * Whether this sentence should use the streaming path.
     * Streaming requires VibeVoice engine, no RVC, and browser support.
     */
    function shouldStreamTTS() {
        const { engine, rvcModel } = resolveVoice();
        return engine === "vibevoice" && !rvcModel && canStreamTTS();
    }

    /** Get or create a shared AudioContext for streaming playback. */
    function _getStreamAudioCtx() {
        if (!_streamAudioCtx || _streamAudioCtx.state === "closed") {
            _streamAudioCtx = new AudioContext({ sampleRate: 24000 });
        }
        // Resume if suspended (autoplay policy)
        if (_streamAudioCtx.state === "suspended") {
            _streamAudioCtx.resume();
        }
        return _streamAudioCtx;
    }

    /**
     * Stream TTS audio for the given text — audio starts playing as chunks
     * arrive from the server.  Returns a Promise that resolves when all
     * audio has finished playing, or rejects on error.
     *
     * Uses Web Audio API: each PCM chunk → AudioBuffer → AudioBufferSourceNode
     * scheduled end-to-end for gapless playback.
     */
    async function fetchTTSStream(text) {
        const { vvModel } = resolveVoice();
        const body = {
            text:            text.trim(),
            model:           vvModel,
            voice:           vvVoiceSelect.value || "en-Carter_man",
            cfg_scale:       parseFloat(localStorage.getItem(LS_VVCFG) || "1.5"),
            seed:            parseInt(localStorage.getItem(LS_VVSEED) || "42", 10),
            inference_steps: parseInt(localStorage.getItem(LS_VVSTEPS) || "10", 10),
        };

        // Create an AbortController so stopSpeaking() can cancel
        _streamAbort = new AbortController();

        const resp = await fetch("/vibevoice_tts/speak-stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
            signal: _streamAbort.signal,
        });

        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ error: "TTS stream failed" }));
            throw new Error(err.error || `HTTP ${resp.status}`);
        }

        const sampleRate = parseInt(resp.headers.get("X-Sample-Rate") || "24000", 10);
        const ctx = _getStreamAudioCtx();

        // If AudioContext sample rate doesn't match, recreate it
        if (ctx.sampleRate !== sampleRate) {
            ctx.close();
            _streamAudioCtx = new AudioContext({ sampleRate });
            if (_streamAudioCtx.state === "suspended") await _streamAudioCtx.resume();
        }
        const audioCtx = _streamAudioCtx;

        const reader = resp.body.getReader();

        // We schedule AudioBufferSourceNodes back-to-back.
        // scheduledEnd tracks the time (in audioCtx.currentTime) when the
        // last scheduled buffer finishes, so the next one starts right after.
        let scheduledEnd = 0;
        let totalSamples = 0;
        let leftover = new Uint8Array(0);  // partial float32 bytes from previous chunk
        const allNodes = [];  // keep refs so we can stop them on abort

        // Minimum samples to schedule at once (avoid scheduling tiny fragments)
        const MIN_CHUNK_SAMPLES = 512;

        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                // Combine leftover bytes with new chunk
                let bytes;
                if (leftover.length > 0) {
                    bytes = new Uint8Array(leftover.length + value.length);
                    bytes.set(leftover);
                    bytes.set(value, leftover.length);
                } else {
                    bytes = value;
                }

                // float32 = 4 bytes per sample — keep any remainder for next iteration
                const usable = bytes.length - (bytes.length % 4);
                leftover = bytes.slice(usable);

                if (usable < 4) continue;

                // Copy into an aligned buffer for Float32Array
                const aligned = new ArrayBuffer(usable);
                new Uint8Array(aligned).set(bytes.subarray(0, usable));
                const float32 = new Float32Array(aligned);

                if (float32.length < MIN_CHUNK_SAMPLES) {
                    // Too small — save entire bytes (including partial remainder)
                    // for next iteration to avoid scheduling many tiny buffers
                    leftover = new Uint8Array(bytes);
                    continue;
                }

                totalSamples += float32.length;

                // Create an AudioBuffer and fill it
                const audioBuf = audioCtx.createBuffer(1, float32.length, sampleRate);
                audioBuf.getChannelData(0).set(float32);

                // Schedule playback
                const source = audioCtx.createBufferSource();
                source.buffer = audioBuf;
                source.connect(audioCtx.destination);
                allNodes.push(source);

                const now = audioCtx.currentTime;
                const startAt = Math.max(scheduledEnd, now);
                source.start(startAt);
                scheduledEnd = startAt + audioBuf.duration;
            }

            // Process any final leftover bytes
            if (leftover.length >= 4) {
                const usable = leftover.length - (leftover.length % 4);
                const aligned = new ArrayBuffer(usable);
                new Uint8Array(aligned).set(leftover.subarray(0, usable));
                const float32 = new Float32Array(aligned);
                if (float32.length > 0) {
                    totalSamples += float32.length;
                    const audioBuf = audioCtx.createBuffer(1, float32.length, sampleRate);
                    audioBuf.getChannelData(0).set(float32);
                    const source = audioCtx.createBufferSource();
                    source.buffer = audioBuf;
                    source.connect(audioCtx.destination);
                    allNodes.push(source);
                    const now = audioCtx.currentTime;
                    const startAt = Math.max(scheduledEnd, now);
                    source.start(startAt);
                    scheduledEnd = startAt + audioBuf.duration;
                }
            }
        } catch (e) {
            // If aborted, stop all scheduled nodes and exit cleanly
            if (e.name === "AbortError") {
                allNodes.forEach(n => { try { n.stop(); } catch (_) {} });
                return;
            }
            throw e;
        } finally {
            _streamAbort = null;
        }

        if (totalSamples === 0) return;

        // Wait until all scheduled audio finishes playing
        const remaining = scheduledEnd - audioCtx.currentTime;
        if (remaining > 0) {
            await new Promise((resolve, reject) => {
                // Use the last node's "ended" event as our signal
                const lastNode = allNodes[allNodes.length - 1];
                if (lastNode) {
                    lastNode.onended = resolve;
                } else {
                    resolve();
                }
                // Safety timeout in case onended never fires (shouldn't happen)
                setTimeout(resolve, (remaining + 0.5) * 1000);
            });
        }
    }

    // ── TTS stop / error helpers ─────────────────────────────────────────

    function stopSpeaking() {
        // Stop queue drain for the current session
        ttsSessionId++;
        sentenceQueue = [];
        sentenceBuf   = "";
        ttsRunning    = false;

        if (currentAudio) {
            currentAudio.pause();
            currentAudio = null;
        }
        // Abort any in-flight streaming fetch
        if (_streamAbort) {
            _streamAbort.abort();
            _streamAbort = null;
        }
        if (currentSpeakBtn) {
            currentSpeakBtn.classList.remove("speaking");
            currentSpeakBtn.innerHTML = "\u{1F50A}";
            currentSpeakBtn = null;
        }
    }

    function showTTSError() {
        const origColor = ttsLabel.style.color;
        ttsLabel.textContent = "TTS error!";
        ttsLabel.style.color = "#f44";
        setTimeout(() => {
            ttsLabel.textContent = "TTS:";
            ttsLabel.style.color = origColor;
        }, 3000);
    }

    // ── sentence queue drain ─────────────────────────────────────────────

    /**
     * Start (or continue) draining sentenceQueue.
     * For each sentence: pre-fetch the next while the current is playing.
     * Stops when the queue is empty AND generation is done (queueDone=true).
     *
     * sessionId is captured at call time so a new send() invalidates old drains.
     */
    async function drainQueue(sessionId, speakBtn, queueDoneRef) {
        if (ttsRunning) return;   // already draining
        ttsRunning = true;

        const useStreaming = shouldStreamTTS();
        let prefetchPromise = null;

        try {
            while (true) {
                if (sentenceQueue.length === 0) {
                    // Nothing ready yet — wait for more sentences or end
                    if (queueDoneRef.done) break;
                    await new Promise(r => setTimeout(r, 50));
                    continue;
                }

                // Abort if session changed (new message sent or stopped)
                if (sessionId !== ttsSessionId) break;

                if (useStreaming) {
                    // ── Streaming path: audio plays as chunks arrive ──────
                    const sentence = sentenceQueue.shift();
                    if (speakBtn) {
                        speakBtn.classList.add("speaking");
                        speakBtn.innerHTML = "\u23F9";
                        currentSpeakBtn = speakBtn;
                    }
                    try {
                        await fetchTTSStream(sentence);
                    } catch (e) {
                        if (e.name === "AbortError") break;
                        console.error("[VibeVoice-TTS] stream error:", e);
                        showTTSError();
                    }
                } else {
                    // ── Non-streaming path: fetch full blob, then play ────
                    let blob;
                    if (prefetchPromise) {
                        blob = await prefetchPromise;
                        prefetchPromise = null;
                    } else {
                        const sentence = sentenceQueue.shift();
                        try {
                            blob = await fetchTTSBlob(sentence);
                        } catch (e) {
                            console.error("[TTS] fetch error:", e);
                            showTTSError();
                            continue;
                        }
                    }

                    if (sessionId !== ttsSessionId) break;

                    // Prefetch the next sentence while we prepare to play
                    if (sentenceQueue.length > 0) {
                        const nextSentence = sentenceQueue.shift();
                        prefetchPromise = fetchTTSBlob(nextSentence).catch(e => {
                            console.error("[TTS] prefetch error:", e);
                            return null;
                        });
                    }

                    // Play current blob
                    if (speakBtn) {
                        speakBtn.classList.add("speaking");
                        speakBtn.innerHTML = "\u23F9";
                        currentSpeakBtn = speakBtn;
                    }
                    try {
                        await playBlob(blob);
                    } catch (e) {
                        console.error("[TTS] play error:", e);
                        showTTSError();
                    }

                    if (sessionId !== ttsSessionId) break;

                    // If prefetch returned null (error), skip it
                    if (prefetchPromise !== null) {
                        const prefetched = await prefetchPromise;
                        prefetchPromise = null;
                        if (prefetched === null) continue;
                        prefetchPromise = Promise.resolve(prefetched);
                    }
                }

                // Check for more work
                if (sentenceQueue.length === 0 && !prefetchPromise && queueDoneRef.done) break;
            }
        } finally {
            ttsRunning = false;
            if (sessionId === ttsSessionId && speakBtn) {
                speakBtn.classList.remove("speaking");
                speakBtn.innerHTML = "\u{1F50A}";
                if (currentSpeakBtn === speakBtn) currentSpeakBtn = null;
            }
        }
    }

    /**
     * Split accumulated buffer into completed sentences.
     * A sentence ends at . ! ? followed by whitespace or end-of-string,
     * or at a newline paragraph break (\n\n).
     * Returns { sentences: string[], remainder: string }
     */
    function extractSentences(buf) {
        const sentences = [];
        // Match sentence-ending punctuation followed by space/newline,
        // or double newline (paragraph break).
        const re = /[^]*?(?:[.!?]["\u201d]?(?:\s|$)|\n\n)/g;
        let lastIndex = 0;
        let m;
        while ((m = re.exec(buf)) !== null) {
            const s = m[0].trim();
            if (s.length > 0) sentences.push(s);
            lastIndex = re.lastIndex;
        }
        return { sentences, remainder: buf.slice(lastIndex) };
    }

    // ── Manual speak (full-text, from speak button) ──────────────────────

    async function speakText(text, btn) {
        if (!ttsAvailable) return;

        // Toggle off if already speaking from this button
        if (currentSpeakBtn === btn) {
            stopSpeaking();
            return;
        }

        stopSpeaking();
        if (!text || !text.trim()) return;

        btn.classList.add("speaking");
        btn.innerHTML = "\u23F9";
        currentSpeakBtn = btn;

        try {
            if (shouldStreamTTS()) {
                await fetchTTSStream(text);
            } else {
                const blob = await fetchTTSBlob(text);
                if (currentSpeakBtn !== btn) return; // cancelled while fetching
                await playBlob(blob);
            }
        } catch (err) {
            if (err.name === "AbortError") return;
            console.error("[TTS]", err);
            showTTSError();
        } finally {
            if (currentSpeakBtn === btn) {
                btn.classList.remove("speaking");
                btn.innerHTML = "\u{1F50A}";
                currentSpeakBtn = null;
            }
        }
    }

    // ── send / stop logic ───────────────────────────────────────────────

    function stopGeneration() {
        console.log("[LLM-Chat] stopGeneration called, abortController:", !!abortController);
        fetch("/llm_chat/stop", { method: "POST" })
            .then(r => console.log("[LLM-Chat] Stop request sent, status:", r.status))
            .catch(e => console.log("[LLM-Chat] Stop request failed:", e));
        if (abortController) {
            abortController.abort();
            abortController = null;
        }
    }

    async function send() {
        const text = inputBox.value.trim();
        if (!text) return;

        // If already generating -> stop
        if (busy) {
            stopGeneration();
            return;
        }

        const model = getWidgetValue("model");
        if (!model) { alert("Select a model first."); return; }

        // Add system prompt on first message
        if (messages.length === 0) {
            const sys = getWidgetValue("system_prompt") || "";
            if (sys.trim()) {
                messages.push({ role: "system", content: sys.trim() });
                appendBubble("system", sys.trim(), "", true);
            }
        }

        messages.push({ role: "user", content: text });
        appendBubble("user", text, "", true);
        inputBox.value = "";
        inputBox.style.height = "36px";

        setUIBusy(true);

        // Reset TTS queue state for this new turn
        stopSpeaking();
        const mySession = ++ttsSessionId;
        sentenceQueue = [];
        sentenceBuf   = "";
        const queueDoneRef = { done: false };

        const ttsMode = ttsAvailable ? ttsModeSelect.value : "off";

        // Create a bubble for the assistant response that we'll stream into
        const assistantBubble = appendBubble("assistant", "", "", true);
        const speakBtn = assistantBubble.querySelector(".llm-speak-btn");
        let fullText = "";

        abortController = new AbortController();

        // Kick off sentence queue drain (no-op for "off" and "full" modes)
        if (ttsMode === "sentence") {
            drainQueue(mySession, speakBtn, queueDoneRef);
        }

        try {
            const resp = await fetch("/llm_chat/send", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    model:          model,
                    messages:       messages.filter(m => m.role !== "meta"),
                    max_tokens:     getWidgetValue("max_tokens")     ?? 512,
                    temperature:    getWidgetValue("temperature")    ?? 0.7,
                    top_p:          getWidgetValue("top_p")          ?? 0.9,
                    context_length: getWidgetValue("context_length") ?? 2048,
                    gpu_layers:     getWidgetValue("gpu_layers")     ?? -1,
                    seed:           getWidgetValue("seed")           ?? 0,
                }),
                signal: abortController.signal,
            });

            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = "";

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });

                // Parse SSE lines
                const lines = buffer.split("\n");
                buffer = lines.pop(); // keep incomplete line in buffer

                for (const line of lines) {
                    if (!line.startsWith("data: ")) continue;
                    const jsonStr = line.slice(6);
                    let event;
                    try { event = JSON.parse(jsonStr); } catch { continue; }

                    if (event.token) {
                        fullText += event.token;
                        // Update text content but preserve the speak button
                        assistantBubble.childNodes[0].textContent = fullText;
                        scrollToBottom();

                        // Feed sentence mode: accumulate and extract complete sentences
                        if (ttsMode === "sentence" && mySession === ttsSessionId) {
                            sentenceBuf += event.token;
                            const { sentences, remainder } = extractSentences(sentenceBuf);
                            sentenceBuf = remainder;
                            for (const s of sentences) {
                                sentenceQueue.push(s);
                            }
                            // Wake up the drain loop if it went idle
                            if (!ttsRunning && sentences.length > 0) {
                                drainQueue(mySession, speakBtn, queueDoneRef);
                            }
                        }

                    } else if (event.error) {
                        throw new Error(event.error);
                    } else if (event.stopped) {
                        if (fullText) {
                            const metaEl = document.createElement("div");
                            metaEl.className = "llm-msg-meta";
                            metaEl.textContent = "stopped";
                            assistantBubble.appendChild(metaEl);
                            messages.push({ role: "assistant", content: fullText, meta: "stopped" });
                        } else {
                            assistantBubble.remove();
                        }
                    } else if (event.done) {
                        // Final stats
                        const meta = `${event.elapsed}s \u00b7 ${event.tokens} tokens`;
                        const metaEl = document.createElement("div");
                        metaEl.className = "llm-msg-meta";
                        metaEl.textContent = meta;
                        assistantBubble.appendChild(metaEl);
                        messages.push({ role: "assistant", content: fullText, meta });

                        if (ttsMode === "sentence" && mySession === ttsSessionId) {
                            // Flush any remaining partial sentence
                            if (sentenceBuf.trim()) {
                                sentenceQueue.push(sentenceBuf.trim());
                                sentenceBuf = "";
                            }
                            queueDoneRef.done = true;
                            // Ensure drain loop is running to finish remaining items
                            if (!ttsRunning) {
                                drainQueue(mySession, speakBtn, queueDoneRef);
                            }
                        } else if (ttsMode === "full" && mySession === ttsSessionId && fullText.trim()) {
                            // Full mode: speak the entire response once done
                            speakText(fullText.trim(), speakBtn);
                        }
                    }
                }
            }

            // If stream ended without a "done" event, still save the text
            if (fullText && !messages.find(m => m === messages[messages.length - 1] && m.role === "assistant")) {
                messages.push({ role: "assistant", content: fullText });
            }

        } catch (err) {
            if (err.name === "AbortError") {
                // User cancelled — save partial response if any
                if (fullText) {
                    const metaEl = document.createElement("div");
                    metaEl.className = "llm-msg-meta";
                    metaEl.textContent = "stopped";
                    assistantBubble.appendChild(metaEl);
                    messages.push({ role: "assistant", content: fullText, meta: "stopped" });
                } else {
                    assistantBubble.remove();
                }
            } else {
                assistantBubble.remove();
                appendBubble("system", `Error: ${err.message}`, "", true);
            }
        } finally {
            abortController = null;
            setUIBusy(false);
            // Mark queue as done so drain loop can exit if still running
            queueDoneRef.done = true;
        }
    }

    // ── events ──────────────────────────────────────────────────────────

    sendBtn.addEventListener("click", send);

    inputBox.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            e.stopPropagation();
            send();
        }
    });

    // auto-grow textarea
    inputBox.addEventListener("input", () => {
        inputBox.style.height = "36px";
        inputBox.style.height = Math.min(inputBox.scrollHeight, 100) + "px";
    });

    // prevent graph keyboard shortcuts when typing
    inputBox.addEventListener("keydown",  (e) => { e.stopPropagation(); });
    inputBox.addEventListener("keyup",    (e) => { e.stopPropagation(); });
    inputBox.addEventListener("keypress", (e) => { e.stopPropagation(); });

    clearBtn.addEventListener("click", () => {
        if (busy) stopGeneration();
        stopSpeaking();
        messages = [];
        renderAllMessages();
    });

    unloadBtn.addEventListener("click", async () => {
        if (busy) stopGeneration();
        stopSpeaking();
        try {
            await fetch("/llm_chat/unload", { method: "POST" });
        } catch (_) {}
        // Also unload the active TTS engine to free GPU memory
        try {
            const engine = engineSelect.value || "kokoro";
            const ttsUnloadUrl = engine === "vibevoice"
                ? "/vibevoice_tts/unload"
                : "/kokoro_tts/unload";
            await fetch(ttsUnloadUrl, { method: "POST" });
        } catch (_) {}
    });

    // ── add as ComfyUI DOM widget ───────────────────────────────────────

    const widget = node.addDOMWidget("chat_window", "custom", root, {
        serialize: false,
        hideOnZoom: false,
    });

    node.size = [420, 620];
    widget.computeSize = () => [420, 440];

    return widget;
}


/* ────────────────────────────────────────────────────────────────────────
   Register the extension
   ──────────────────────────────────────────────────────────────────────── */

app.registerExtension({
    name: "LLMTools.ChatWidget",

    async beforeRegisterNodeDef(nodeType, nodeData, appRef) {
        if (nodeData.name !== "LLMChatNode") return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            origCreated?.apply(this, arguments);
            createChatWidget(this);
        };
    },

    nodeCreated(node) {
        if (node.comfyClass !== "LLMChatNode") return;
        node.color = "#1e3a5f";
        node.bgcolor = "#1a1a2e";
    },
});
