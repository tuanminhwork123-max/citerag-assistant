(() => {
  const DEMO_QUERIES = [
    "What is the daily meal reimbursement cap and P1 incident response SLA?",
    "What is NovaTech's cryptocurrency trading policy?",
  ];

  const ICONS = {
    fileText: `<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/></svg>`,
    trash: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>`,
    shieldCheck: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/></svg>`,
    shieldAlert: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4"/><path d="M12 16h.01"/></svg>`,
    bookmark: `<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`,
    bookmarkLg: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`,
    messageSquare: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>`,
    folderOpen: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/></svg>`,
  };

  const ABSTENTION_MESSAGE =
    "This topic isn't covered in your uploaded documents, so no answer was generated.";

  const state = {
    documents: [],
    turns: [],
    activeTurnId: null,
    activeCitationIndex: 1,
    busy: false,
    uploading: false,
  };

  const els = {
    healthText: document.getElementById("health-text"),
    preferLlm: document.getElementById("prefer-llm-checkbox"),
    docCountBadge: document.getElementById("doc-count-badge"),
    documentList: document.getElementById("document-list"),
    uploadBtn: document.getElementById("upload-btn"),
    uploadBtnLabel: document.querySelector("#upload-btn .btn-upload-label"),
    uploadInput: document.getElementById("file-upload-input"),
    uploadStatus: document.getElementById("upload-status"),
    chatFeed: document.getElementById("chat-feed"),
    askForm: document.getElementById("ask-form"),
    questionInput: document.getElementById("question-input"),
    askSubmitBtn: document.getElementById("ask-submit-btn"),
    askSubmitLabel: document.querySelector("#ask-submit-btn .btn-primary-label"),
    clearChatBtn: document.getElementById("clear-chat-btn"),
    inspectorBody: document.getElementById("inspector-body"),
    citationCountBadge: document.getElementById("citation-count-badge"),
  };

  const HTML_ESCAPE_MAP = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  };

  function escapeHtml(text) {
    return String(text == null ? "" : text).replace(/[&<>"']/g, (ch) => HTML_ESCAPE_MAP[ch]);
  }

  function extractErrorMessage(data, fallback) {
    if (!data || data.detail == null) return fallback;
    if (typeof data.detail === "string") return data.detail || fallback;
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      const first = data.detail[0];
      if (typeof first === "string") return first;
      if (first && typeof first.msg === "string") return first.msg;
    }
    return fallback;
  }

  function formatDocFilename(filename) {
    return String(filename || "").replace(/_/g, " ").replace(/\s+/g, " ").trim();
  }

  function formatDocTitle(filename) {
    return formatDocFilename(filename).replace(/\.(pdf|md|txt)$/i, "");
  }

  function formatInlineAnswer(answerText, turnId, citations) {
    const validIndices = new Set(
      Array.isArray(citations) ? citations.map((c) => Number(c.index)) : []
    );
    const escaped = escapeHtml(answerText);
    return escaped
      .split(/(`[^`]+`)/g)
      .map((part) => {
        if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
          return `<code>${part.slice(1, -1)}</code>`;
        }
        const withBold = part.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
        return withBold.replace(/\[(\d+)\]/g, (match, num) => {
          const idx = Number(num);
          if (!validIndices.has(idx)) return match;
          const isActive = state.activeTurnId === turnId && state.activeCitationIndex === idx;
          return `<button type="button" class="inline-cite-btn${isActive ? " active" : ""}" data-turn-id="${escapeHtml(turnId)}" data-cite-idx="${idx}" title="View source quote [${idx}]" aria-label="View source quote ${idx}">[${idx}]</button>`;
        });
      })
      .join("");
  }

  async function refreshHealthAndDocuments() {
    try {
      const [healthRes, docsRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/documents"),
      ]);
      if (healthRes.ok) {
        const health = await healthRes.json().catch(() => ({}));
        const docs = Number(health.documents_indexed ?? 0);
        if (els.healthText) {
          els.healthText.textContent = docs === 1 ? "1 document ready" : `${docs} documents ready`;
        }
      }
      if (docsRes.ok) {
        const docs = await docsRes.json().catch(() => []);
        state.documents = Array.isArray(docs) ? docs : [];
        renderDocuments();
      }
    } catch (_err) {
      if (els.healthText) {
        els.healthText.textContent = "Documents unavailable";
      }
    }
  }

  function renderDocuments() {
    if (els.docCountBadge) {
      els.docCountBadge.textContent = String(state.documents.length);
    }
    if (!els.documentList) return;

    if (!state.documents.length) {
      els.documentList.innerHTML = `
        <div class="inspector-empty">
          <div class="empty-icon">${ICONS.folderOpen}</div>
          <p class="inspector-empty-title">No documents uploaded</p>
          <p class="inspector-empty-copy">Upload a PDF, Markdown, or text file to start asking questions.</p>
        </div>
      `;
      return;
    }

    els.documentList.innerHTML = state.documents
      .map((doc) => {
        const ext = (doc.filename.split(".").pop() || "txt").toLowerCase();
        const badgeClass = ext === "pdf" ? "doc-ext-pdf" : "doc-ext-md";
        const pageLabel = doc.page_count === 1 ? "1 page" : `${doc.page_count} pages`;
        const displayFilename = formatDocFilename(doc.filename);
        return `
          <article class="doc-card" data-doc-id="${escapeHtml(doc.doc_id)}">
            <div class="doc-card-top">
              <div class="doc-title-wrap">
                <span class="doc-ext-badge ${badgeClass}">${ICONS.fileText}<span>${escapeHtml(ext.toUpperCase())}</span></span>
                <span class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(displayFilename)}</span>
              </div>
              <button type="button" class="btn-delete-doc" data-delete-id="${escapeHtml(doc.doc_id)}" title="Remove ${escapeHtml(doc.filename)}" aria-label="Remove ${escapeHtml(doc.filename)}">
                ${ICONS.trash}
              </button>
            </div>
            <div class="doc-meta">
              <span class="doc-meta-pill">${escapeHtml(pageLabel)}</span>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderChat({ scrollToBottom = false } = {}) {
    if (!els.chatFeed) return;

    if (!state.turns.length) {
      els.chatFeed.innerHTML = `
        <div class="inspector-empty">
          <div class="empty-icon">${ICONS.messageSquare}</div>
          <p class="inspector-empty-title">Ask about your company docs</p>
          <p class="inspector-empty-copy">Every answer links directly to the exact page in your uploaded documents.</p>
        </div>
      `;
      return;
    }

    els.chatFeed.innerHTML = state.turns
      .map((turn) => {
        const res = turn.response;
        const isGrounded = !res.abstained;
        const isFocused = state.activeTurnId === turn.id;

        const verdictHtml = isGrounded
          ? `<span class="verdict-badge verdict-grounded">${ICONS.shieldCheck}<span>Verified from your docs</span></span>`
          : res.isError
            ? `<span class="verdict-badge verdict-abstained">${ICONS.shieldAlert}<span>Search failed</span></span>`
            : `<span class="verdict-badge verdict-abstained">${ICONS.shieldAlert}<span>Not found in your docs</span></span>`;

        const citationPillsHtml =
          isGrounded && Array.isArray(res.citations) && res.citations.length
            ? `<div class="citation-pills-row">
                ${res.citations
                  .map((c) => {
                    const active = isFocused && state.activeCitationIndex === c.index;
                    const displayTitle = formatDocTitle(c.filename);
                    return `<button type="button" class="source-pill-btn${active ? " active" : ""}" data-turn-id="${escapeHtml(turn.id)}" data-cite-idx="${c.index}" title="${escapeHtml(c.filename)} — Page ${c.page_number}">
                      <span class="source-pill-num">[${c.index}]</span>
                      <span class="source-pill-text">${escapeHtml(displayTitle)} &middot; Page ${c.page_number}</span>
                    </button>`;
                  })
                  .join("")}
              </div>`
            : "";

        const answerBodyHtml = isGrounded
          ? `<div class="answer-prose">${formatInlineAnswer(res.answer, turn.id, res.citations)}</div>`
          : res.isError
            ? `<div class="answer-prose answer-abstained">${escapeHtml(res.answer)}</div>`
            : `<div class="answer-prose answer-abstained">${escapeHtml(ABSTENTION_MESSAGE)}</div>`;

        return `
          <div class="turn-group">
            <div class="user-bubble">${escapeHtml(turn.question)}</div>
            <article class="assistant-card ${isGrounded ? (isFocused ? "grounded-active" : "") : "abstained-card"}" data-card-turn-id="${escapeHtml(turn.id)}">
              <div class="card-badges">
                ${verdictHtml}
              </div>
              ${answerBodyHtml}
              ${citationPillsHtml}
            </article>
          </div>
        `;
      })
      .join("");

    if (scrollToBottom) {
      els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
    }
  }

  function renderInspector() {
    if (!els.inspectorBody) return;

    const activeTurn = state.turns.find((t) => t.id === state.activeTurnId);
    if (
      !activeTurn ||
      activeTurn.response.abstained ||
      !Array.isArray(activeTurn.response.citations) ||
      !activeTurn.response.citations.length
    ) {
      if (els.citationCountBadge) {
        els.citationCountBadge.textContent = "0";
      }
      els.inspectorBody.innerHTML = `
        <div class="inspector-empty">
          <div class="empty-icon">${ICONS.bookmarkLg}</div>
          <p class="inspector-empty-title">No source quotes yet</p>
          <p class="inspector-empty-copy">Ask a question or click any <code>[1]</code> citation to read the matching passage from your documents.</p>
        </div>
      `;
      return;
    }

    const citations = activeTurn.response.citations;
    if (els.citationCountBadge) {
      els.citationCountBadge.textContent = String(citations.length);
    }

    const cardsHtml = citations
      .map((c) => {
        const isActive = state.activeCitationIndex === c.index;
        const displayTitle = formatDocTitle(c.filename);
        return `
          <article
            class="excerpt-card${isActive ? " active" : ""}"
            data-inspector-cite="${c.index}"
            tabindex="0"
            role="button"
            aria-pressed="${isActive ? "true" : "false"}"
            aria-label="Source quote ${c.index} from ${escapeHtml(displayTitle)}, page ${c.page_number}"
          >
            <div class="excerpt-head">
              <div class="excerpt-title">
                <span class="excerpt-index">[${c.index}]</span>
                <span class="excerpt-filename" title="${escapeHtml(c.filename)}">${escapeHtml(displayTitle)}</span>
              </div>
              <span class="excerpt-page-pill">${ICONS.bookmark}<span>Page ${c.page_number}</span></span>
            </div>
            <blockquote class="excerpt-quote">${escapeHtml(c.excerpt)}</blockquote>
          </article>
        `;
      })
      .join("");

    els.inspectorBody.innerHTML = cardsHtml;
  }

  function selectCitation(turnId, citationIndex, { restoreInspectorFocus = false } = {}) {
    state.activeTurnId = turnId;
    state.activeCitationIndex = citationIndex;
    renderChat();
    renderInspector();

    const targetCard = els.inspectorBody
      ? els.inspectorBody.querySelector(`[data-inspector-cite="${citationIndex}"]`)
      : null;
    if (targetCard) {
      targetCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      if (restoreInspectorFocus) {
        targetCard.focus({ preventScroll: true });
      }
    }
  }

  function setAskBusy(isBusy) {
    state.busy = isBusy;
    if (els.askSubmitBtn) {
      els.askSubmitBtn.disabled = isBusy;
      els.askSubmitBtn.setAttribute("aria-busy", String(isBusy));
    }
    if (els.askSubmitLabel) {
      els.askSubmitLabel.textContent = isBusy ? "Searching…" : "Ask";
    }
  }

  function setUploadBusy(isBusy) {
    state.uploading = isBusy;
    if (els.uploadBtn) {
      els.uploadBtn.disabled = isBusy;
      els.uploadBtn.setAttribute("aria-busy", String(isBusy));
    }
    if (els.uploadBtnLabel) {
      els.uploadBtnLabel.textContent = isBusy ? "Uploading…" : "Upload Document";
    }
  }

  async function askQuestion(questionText, { preserveInspectorOnAbstain = false } = {}) {
    const cleaned = questionText.trim();
    if (!cleaned || state.busy) return;

    setAskBusy(true);

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: cleaned,
          top_k: 3,
          prefer_llm: Boolean(els.preferLlm && els.preferLlm.checked),
        }),
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(extractErrorMessage(data, "Unable to answer question."));
      }

      const turnId = `turn-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      state.turns.push({ id: turnId, question: cleaned, response: data });

      if (!data.abstained && Array.isArray(data.citations) && data.citations.length > 0) {
        state.activeTurnId = turnId;
        state.activeCitationIndex = data.citations[0].index;
      } else if (!preserveInspectorOnAbstain) {
        state.activeTurnId = turnId;
        state.activeCitationIndex = 1;
      }

      renderChat({ scrollToBottom: true });
      renderInspector();
    } catch (error) {
      const turnId = `turn-err-${Date.now()}`;
      state.turns.push({
        id: turnId,
        question: cleaned,
        response: {
          question: cleaned,
          answer: `Unable to search your documents: ${error.message}`,
          abstained: true,
          isError: true,
          confidence: 0,
          engine: "error",
          citations: [],
        },
      });
      if (!preserveInspectorOnAbstain) {
        state.activeTurnId = turnId;
        state.activeCitationIndex = 1;
      }
      renderChat({ scrollToBottom: true });
      renderInspector();
    } finally {
      setAskBusy(false);
    }
  }

  async function handleUpload(file) {
    if (!file || state.uploading) return;
    setUploadBusy(true);
    if (els.uploadStatus) {
      els.uploadStatus.className = "upload-status";
      els.uploadStatus.textContent = `Uploading ${formatDocFilename(file.name)}…`;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(extractErrorMessage(data, "Upload failed"));
      }
      if (els.uploadStatus) {
        const pageLabel = data.page_count === 1 ? "1 page" : `${data.page_count} pages`;
        els.uploadStatus.className = "upload-status success";
        els.uploadStatus.textContent = `Added ${formatDocFilename(data.filename)} (${pageLabel})`;
      }
      await refreshHealthAndDocuments();
    } catch (error) {
      if (els.uploadStatus) {
        els.uploadStatus.className = "upload-status error";
        els.uploadStatus.textContent = error.message;
      }
    } finally {
      setUploadBusy(false);
      if (els.uploadInput) {
        els.uploadInput.value = "";
      }
    }
  }

  async function handleDeleteDocument(docId) {
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
        method: "DELETE",
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(extractErrorMessage(data, "Failed to remove document."));
      }
      if (els.uploadStatus) {
        els.uploadStatus.className = "upload-status";
        els.uploadStatus.textContent = "Document removed.";
      }
      await refreshHealthAndDocuments();
    } catch (error) {
      if (els.uploadStatus) {
        els.uploadStatus.className = "upload-status error";
        els.uploadStatus.textContent = error.message;
      }
    }
  }

  // Event listeners
  if (els.uploadBtn && els.uploadInput) {
    els.uploadBtn.addEventListener("click", () => {
      if (!state.uploading) els.uploadInput.click();
    });
    els.uploadInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      handleUpload(file);
    });
  }

  if (els.documentList) {
    els.documentList.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-delete-id]");
      if (btn) {
        handleDeleteDocument(btn.getAttribute("data-delete-id"));
      }
    });
  }

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (state.busy) return;
      const q = chip.getAttribute("data-question");
      if (q) {
        if (els.questionInput) els.questionInput.value = "";
        askQuestion(q);
      }
    });
  });

  if (els.askForm) {
    els.askForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (state.busy) return;
      const q = els.questionInput ? els.questionInput.value : "";
      if (!q.trim()) return;
      if (els.questionInput) els.questionInput.value = "";
      askQuestion(q);
    });
  }

  if (els.clearChatBtn) {
    els.clearChatBtn.addEventListener("click", () => {
      state.turns = [];
      state.activeTurnId = null;
      state.activeCitationIndex = 1;
      renderChat();
      renderInspector();
    });
  }

  if (els.chatFeed) {
    els.chatFeed.addEventListener("click", (e) => {
      const citeBtn = e.target.closest("[data-cite-idx]");
      if (citeBtn) {
        const turnId = citeBtn.getAttribute("data-turn-id");
        const citeIdx = Number(citeBtn.getAttribute("data-cite-idx"));
        selectCitation(turnId, citeIdx);
        return;
      }

      const card = e.target.closest("[data-card-turn-id]");
      if (card) {
        if (window.getSelection && window.getSelection().toString()) return;
        const turnId = card.getAttribute("data-card-turn-id");
        const turn = state.turns.find((t) => t.id === turnId);
        if (turn && !turn.response.abstained && Array.isArray(turn.response.citations) && turn.response.citations.length) {
          selectCitation(turnId, turn.response.citations[0].index);
        }
      }
    });
  }

  if (els.inspectorBody) {
    els.inspectorBody.addEventListener("click", (e) => {
      const card = e.target.closest("[data-inspector-cite]");
      if (card && state.activeTurnId) {
        const citeIdx = Number(card.getAttribute("data-inspector-cite"));
        selectCitation(state.activeTurnId, citeIdx);
      }
    });

    els.inspectorBody.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const card = e.target.closest("[data-inspector-cite]");
      if (card && state.activeTurnId) {
        e.preventDefault();
        const citeIdx = Number(card.getAttribute("data-inspector-cite"));
        selectCitation(state.activeTurnId, citeIdx, { restoreInspectorFocus: true });
      }
    });
  }

  async function bootstrap() {
    await refreshHealthAndDocuments();
    // Auto-run 2 demo queries on initial load to show a verified answer and an out-of-docs response
    await askQuestion(DEMO_QUERIES[0]);
    await askQuestion(DEMO_QUERIES[1], { preserveInspectorOnAbstain: true });
  }

  bootstrap();
})();
