/* AI Object Remover - editor frontend (vanilla JS + Canvas API) */
(function () {
  "use strict";

  var MAX_FILE_SIZE = 15 * 1024 * 1024;
  var MAX_DIM = 4096;
  var MAX_PIXELS = 16777216;

  var $ = function (id) { return document.getElementById(id); };
  var uploadZone = $("uploadZone"), fileInput = $("fileInput"), pickImageBtn = $("pickImageBtn");
  var canvasWrap = $("canvasWrap"), canvasScroll = $("canvasScroll"), imageCanvas = $("imageCanvas"), overlayCanvas = $("overlayCanvas");
  var toolbar = $("toolbar");
  var processingOverlay = $("processingOverlay"), processingStatus = $("processingStatus"), processingDetail = $("processingDetail");
  var resultSection = $("resultSection"), compareOriginal = $("compareOriginalCanvas"), compareEdited = $("compareEditedCanvas");
  var downloadBtn = $("downloadBtn"), startAgainBtn = $("startAgainBtn"), jobMessage = $("jobMessage"), statusChip = $("statusChip");
  var toolBrush = $("toolBrush"), toolEraser = $("toolEraser");
  var brushSizeInput = $("brushSize"), brushSizeVal = $("brushSizeVal");
  var btnUndo = $("btnUndo"), btnRedo = $("btnRedo"), btnClear = $("btnClear"), btnRemove = $("btnRemove");
  var btnZoomIn = $("btnZoomIn"), btnZoomOut = $("btnZoomOut"), btnZoomFit = $("btnZoomFit"), zoomLabel = $("zoomLabel");
  var compareSlider = $("compareSlider"), backToEditorBtn = $("backToEditorBtn");

  var state = {
    origFile: null, origImage: null,
    origWidth: 0, origHeight: 0,
    strokes: [], redoStrokes: [], tool: "brush",
    zoom: 1, fitWidth: 0,
    jobId: null, busy: false,
    resultUrl: null,
  };

  var maskCanvas = document.createElement("canvas");
  var maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  var imageCtx = imageCanvas.getContext("2d");
  var overlayCtx = overlayCanvas.getContext("2d");

  var painting = false, currentStroke = null, activePointerId = null;

  var ACTIVE_TOOL_CLASSES = ["border-blue-600", "bg-blue-50", "text-blue-700"];
  var INACTIVE_TOOL_CLASSES = ["border-gray-200", "bg-white", "text-gray-700"];

  function init() {
    canvasWrap.addEventListener("pointerdown", onPointerDown);
    canvasWrap.addEventListener("pointermove", onPointerMove);
    canvasWrap.addEventListener("pointerup", onPointerEnd);
    canvasWrap.addEventListener("pointercancel", onPointerEnd);

    pickImageBtn.addEventListener("click", function (e) { e.stopPropagation(); fileInput.click(); });
    uploadZone.addEventListener("click", function () { if (!state.busy) fileInput.click(); });
    fileInput.addEventListener("change", function (e) { if (e.target.files[0]) handleFile(e.target.files[0]); });
    ["dragenter", "dragover"].forEach(function (ev) {
      uploadZone.addEventListener(ev, function (e) {
        e.preventDefault();
        uploadZone.classList.add("border-blue-600", "bg-blue-50");
      });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      uploadZone.addEventListener(ev, function (e) {
        e.preventDefault();
        uploadZone.classList.remove("border-blue-600", "bg-blue-50");
      });
    });
    uploadZone.addEventListener("drop", function (e) {
      var files = e.dataTransfer.files;
      if (files.length) handleFile(files[0]);
    });

    toolBrush.addEventListener("click", function () { setTool("brush"); });
    toolEraser.addEventListener("click", function () { setTool("eraser"); });
    brushSizeInput.addEventListener("input", function (e) { brushSizeVal.textContent = e.target.value + " px"; });

    btnUndo.addEventListener("click", undoStroke);
    btnRedo.addEventListener("click", redoStroke);
    btnClear.addEventListener("click", clearSelection);
    btnRemove.addEventListener("click", startRemove);
    startAgainBtn.addEventListener("click", startAgain);
    backToEditorBtn.addEventListener("click", backToEditor);
    btnZoomIn.addEventListener("click", function () { setZoom(state.zoom * 1.5); });
    btnZoomOut.addEventListener("click", function () { setZoom(state.zoom / 1.5); });
    btnZoomFit.addEventListener("click", function () { setZoom(1); });
    compareSlider.addEventListener("input", function () { applyCompare(); });
    document.addEventListener("keydown", function (e) {
      if (!(e.ctrlKey || e.metaKey)) return;
      var k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) { e.preventDefault(); undoStroke(); }
      else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); redoStroke(); }
    });

    window.addEventListener("resize", function () {
      if (state.origImage) layoutCanvases();
    });
  }

  function setStatus(text) { statusChip.textContent = text; }

  function setTool(tool) {
    state.tool = tool;
    var on = tool === "brush" ? toolBrush : toolEraser;
    var off = tool === "brush" ? toolEraser : toolBrush;
    on.classList.add.apply(on.classList, ACTIVE_TOOL_CLASSES);
    on.classList.remove.apply(on.classList, INACTIVE_TOOL_CLASSES);
    off.classList.remove.apply(off.classList, ACTIVE_TOOL_CLASSES);
    off.classList.add.apply(off.classList, INACTIVE_TOOL_CLASSES);
  }

  /* ---------------- upload ---------------- */
  function validateFile(file) {
    var allowed = ["image/jpeg", "image/png", "image/webp"];
    if (allowed.indexOf(file.type) === -1) { showMessage("Unsupported file type. Use JPG, JPEG, PNG or WebP.", true); return false; }
    if (file.size === 0) { showMessage("The file is empty.", true); return false; }
    if (file.size > MAX_FILE_SIZE) { showMessage("File too large. Maximum size is 15 MB.", true); return false; }
    return true;
  }

  function handleFile(file) {
    if (state.busy || state.origFile) return; // one active image only
    if (!validateFile(file)) return;
    setBusy(true);
    processingStatus.textContent = "Reading image…";
    processingDetail.textContent = "";
    showProcessing(true);
    loadImageFromFile(file).then(function (img) {
      if (img.width < 64 || img.height < 64) throw new Error("Image too small (minimum 64x64 px).");
      if (img.width > MAX_DIM || img.height > MAX_DIM) throw new Error("Image too large (maximum 4096 px on any side).");
      if (img.width * img.height > MAX_PIXELS) throw new Error("Image has too many pixels (max ~16 MP).");
      state.origFile = file;
      state.origImage = img;
      state.origWidth = img.width;
      state.origHeight = img.height;
      state.strokes = [];
      state.redoStrokes = [];
      state.zoom = 1;
      // Mask internal size = original image size. Image canvas uses the same
      // internal dimensions (display scaling is done by CSS), so coordinates
      // convert between the two with a single rect-based scale factor.
      maskCanvas.width = img.width;
      maskCanvas.height = img.height;
      imageCanvas.width = img.width;
      imageCanvas.height = img.height;
      imageCtx.drawImage(img, 0, 0, img.width, img.height);
      uploadZone.classList.add("hidden");
      canvasScroll.classList.remove("hidden");
      toolbar.classList.remove("hidden");
      resultSection.classList.add("hidden");
      $("adsResultBelow").classList.add("hidden");
      setTool("brush");
      // Initialize the mask to opaque black (nothing selected) BEFORE laying
      // out the overlay, then paint the (empty) overlay from that mask.
      renderMask();
      layoutCanvases();
      updateButtons();
      setBusy(false);
      showProcessing(false);
      setStatus("Ready");
    }).catch(function (err) {
      setBusy(false);
      showProcessing(false);
      showMessage(err.message || "Failed to load image.", true);
    });
  }

  function loadImageFromFile(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error("Unable to decode image.")); };
      img.src = url;
    });
  }

  /* ---------------- canvas layout (aspect preserved, responsive) ---------------- */
  // The image canvas and the mask canvas both use the ORIGINAL image
  // dimensions internally (matching sizes, spec requirement). CSS scales the
  // image canvas for display; the overlay canvas is kept at display
  // resolution and redrawn from the mask whenever the layout changes.
  // Pointer coordinates are always converted with getBoundingClientRect()
  // at event time, so painting stays accurate after resize/zoom.
  function layoutCanvases() {
    if (!state.origImage) return;
    if (state.zoom <= 1) {
      canvasWrap.style.width = "";
      // Reading clientWidth forces layout and records the fit width.
      state.fitWidth = canvasScroll.clientWidth || state.fitWidth;
    } else if (state.fitWidth) {
      canvasWrap.style.width = Math.round(state.fitWidth * state.zoom) + "px";
    }
    syncOverlaySize();
    updateOverlay();
  }

  function setZoom(z) {
    var clamped = Math.max(1, Math.min(4, z));
    // Snap near-1 values to exactly 1 so "Fit" is stable.
    state.zoom = clamped < 1.05 ? 1 : clamped;
    zoomLabel.textContent = Math.round(state.zoom * 100) + "%";
    layoutCanvases();
  }

  function syncOverlaySize() {
    var rect = imageCanvas.getBoundingClientRect();
    var w = Math.max(1, Math.round(rect.width));
    var h = Math.max(1, Math.round(rect.height));
    if (overlayCanvas.width !== w || overlayCanvas.height !== h) {
      overlayCanvas.width = w;
      overlayCanvas.height = h;
    }
  }

  function toOriginalCoords(clientX, clientY) {
    var rect = imageCanvas.getBoundingClientRect();
    // imageCanvas.width === maskCanvas.width === original image width.
    var x = (clientX - rect.left) * (imageCanvas.width / rect.width);
    var y = (clientY - rect.top) * (imageCanvas.height / rect.height);
    return {
      x: Math.max(0, Math.min(x, imageCanvas.width)),
      y: Math.max(0, Math.min(y, imageCanvas.height)),
    };
  }

  function brushSizeOriginal() {
    var rect = imageCanvas.getBoundingClientRect();
    var scale = rect.width > 0 ? imageCanvas.width / rect.width : 1;
    return parseFloat(brushSizeInput.value) * scale;
  }

  /* ---------------- painting (Pointer Events: mouse + pen + touch) ---------------- */
  function onPointerDown(e) {
    if (state.busy || !state.origFile || painting) return;
    if (e.pointerType === "mouse" && e.button !== 0) return; // left button only
    e.preventDefault();
    try { canvasWrap.setPointerCapture(e.pointerId); } catch (err) { /* synthetic/inactive pointer */ }
    painting = true;
    activePointerId = e.pointerId;
    state.redoStrokes = []; // a new stroke invalidates redo history
    var pt = toOriginalCoords(e.clientX, e.clientY);
    currentStroke = {
      tool: state.tool,
      size: brushSizeOriginal(),
      points: [pt],
    };
    drawSegment(maskCtx, null, pt, currentStroke.tool, currentStroke.size);
    updateOverlay();
    updateButtons();
    setStatus("Painting");
  }

  function onPointerMove(e) {
    if (!painting || !currentStroke || e.pointerId !== activePointerId) return;
    e.preventDefault();
    // Coalesced events give the intermediate points the browser sampled
    // between moves, so fast drags stay smooth instead of polygonal.
    var evts = [];
    try { evts = e.getCoalescedEvents ? e.getCoalescedEvents() : []; } catch (err) { evts = []; }
    if (!evts || !evts.length) evts = [e];
    for (var i = 0; i < evts.length; i++) {
      addStrokePoint(toOriginalCoords(evts[i].clientX, evts[i].clientY));
    }
    if (currentStroke.points.length > 1) updateOverlay();
  }

  // Append a point (subdividing long jumps so spacing stays <= size/3) and
  // paint only the new segment onto the mask — no full replay per move.
  function addStrokePoint(p) {
    var pts = currentStroke.points;
    var last = pts[pts.length - 1];
    var dist = Math.hypot(p.x - last.x, p.y - last.y);
    if (dist < 1) return;
    var step = Math.max(1, currentStroke.size / 3);
    var n = Math.max(1, Math.ceil(dist / step));
    for (var k = 1; k <= n; k++) {
      var q = {
        x: last.x + (p.x - last.x) * (k / n),
        y: last.y + (p.y - last.y) * (k / n),
      };
      drawSegment(maskCtx, pts[pts.length - 1], q, currentStroke.tool, currentStroke.size);
      pts.push(q);
    }
  }

  function onPointerEnd(e) {
    if (!painting) return;
    if (e && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
    painting = false;
    activePointerId = null;
    if (currentStroke && currentStroke.points.length) state.strokes.push(currentStroke);
    currentStroke = null;
    updateButtons();
    setStatus(state.strokes.length ? "Selection ready" : "Ready");
  }

  // Paint one segment (from -> to, or a dot when from is null) on a context.
  function drawSegment(ctx, from, to, tool, size) {
    var color = tool === "eraser" ? "#000000" : "#ffffff";
    ctx.fillStyle = color;
    ctx.strokeStyle = color;
    ctx.lineWidth = size;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.arc(to.x, to.y, size / 2, 0, Math.PI * 2);
    ctx.fill();
    if (from) {
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }
  }

  function drawStroke(ctx, stroke) {
    for (var i = 0; i < stroke.points.length; i++) {
      drawSegment(ctx, i ? stroke.points[i - 1] : null, stroke.points[i], stroke.tool, stroke.size);
    }
  }

  function renderMask() {
    if (!state.origWidth) return;
    maskCtx.fillStyle = "#000000";
    maskCtx.fillRect(0, 0, state.origWidth, state.origHeight);
    state.strokes.forEach(function (s) { drawStroke(maskCtx, s); });
    if (currentStroke) drawStroke(maskCtx, currentStroke);
  }

  function updateOverlay() {
    if (!overlayCanvas.width || !state.origWidth) return;
    // ROOT CAUSE FIX: the binary mask is opaque black (0) / opaque white
    // (255), so its ALPHA is 1 everywhere. The old overlay code used
    // globalCompositeOperation="source-in", which keeps pixels wherever the
    // destination alpha is non-zero — i.e. everywhere — turning the whole
    // image red. Instead, derive overlay alpha from mask LUMINANCE: white
    // mask pixels become translucent red, black mask pixels transparent.
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    overlayCtx.drawImage(maskCanvas, 0, 0, overlayCanvas.width, overlayCanvas.height);
    var imgData = overlayCtx.getImageData(0, 0, overlayCanvas.width, overlayCanvas.height);
    var d = imgData.data;
    for (var i = 0; i < d.length; i += 4) {
      if (d[i] > 127) {
        d[i] = 255; d[i + 1] = 0; d[i + 2] = 0; d[i + 3] = 115; // rgba(255,0,0,0.45)
      } else {
        d[i + 3] = 0; // preserve area: fully transparent
      }
    }
    overlayCtx.putImageData(imgData, 0, 0);
  }

  function undoStroke() {
    if (state.busy || !state.strokes.length) return;
    state.redoStrokes.push(state.strokes.pop());
    renderMask();
    updateOverlay();
    updateButtons();
  }

  function redoStroke() {
    if (state.busy || !state.redoStrokes.length) return;
    state.strokes.push(state.redoStrokes.pop());
    renderMask();
    updateOverlay();
    updateButtons();
  }

  function clearSelection() {
    if (state.busy) return;
    state.strokes = [];
    state.redoStrokes = [];
    renderMask();
    updateOverlay();
    updateButtons();
    setStatus("Ready");
  }

  function updateButtons() {
    var has = state.strokes.length > 0;
    btnUndo.disabled = !has || state.busy;
    btnRedo.disabled = !state.redoStrokes.length || state.busy;
    btnClear.disabled = !has || state.busy;
    btnRemove.disabled = !has || state.busy;
  }

  /* ---------------- remove object ---------------- */
  function canvasToBlob(canvas) {
    return new Promise(function (resolve) { canvas.toBlob(resolve, "image/png"); });
  }

  function startRemove() {
    if (state.busy || !state.origFile) return; // blocks double-clicks
    if (!state.strokes.length) { showMessage("Please paint over the area you want to remove first.", true); return; }
    setBusy(true);
    processingStatus.textContent = "Uploading image…";
    processingDetail.textContent = "Sending image and selection to the server.";
    showProcessing(true);
    canvasToBlob(maskCanvas).then(function (maskBlob) {
      var form = new FormData();
      form.append("image", state.origFile);
      form.append("mask", maskBlob, "mask.png");
      return fetch("/api/jobs", { method: "POST", body: form });
    }).then(function (res) {
      if (res.status === 429) throw new Error("Too many people are using the tool right now. Please try again in a little while.");
      if (res.status === 409) throw new Error("You already have an image being processed. Please wait for it to finish.");
      if (!res.ok) return res.json().catch(function () { return {}; }).then(function (e) { throw new Error(e.detail || "Failed to start processing."); });
      return res.json();
    }).then(function (data) {
      state.jobId = data.job_id;
      processingStatus.textContent = "Waiting in queue…";
      processingDetail.textContent = "Your turn is coming up.";
      setStatus("Queued");
      pollJob(data.job_id);
    }).catch(function (err) {
      setBusy(false);
      showProcessing(false);
      setStatus("Failed");
      showMessage(err.message || "Processing failed. Please try again.", true);
      updateButtons();
    });
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  function pollJob(jobId) {
    fetch("/api/jobs/" + encodeURIComponent(jobId)).then(function (res) {
      if (!res.ok) throw new Error("Job not found. Please try again.");
      return res.json();
    }).then(function (data) {
      if (data.status === "completed") {
        showProcessing(false);
        setBusy(false);
        setStatus("Done");
        showResult(jobId);
        return;
      }
      if (data.status === "failed") {
        setBusy(false);
        showProcessing(false);
        setStatus("Failed");
        showMessage(data.error || "Processing failed. Please try again.", true);
        updateButtons();
        return;
      }
      if (data.status === "processing") {
        processingStatus.textContent = "Removing object…";
        processingDetail.textContent = "LaMa is reconstructing the selected area.";
        setStatus("Removing…");
        setTimeout(function () { pollJob(jobId); }, 1200);
      } else {
        processingStatus.textContent = "Waiting in queue…";
        setStatus("Queued");
        setTimeout(function () { pollJob(jobId); }, 1500);
      }
    }).catch(function (err) {
      setBusy(false);
      showProcessing(false);
      setStatus("Failed");
      showMessage(err.message || "Failed to check processing status.", true);
    });
  }

  /* ---------------- result ---------------- */
  function drawToCanvas(canvas, img) {
    var scale = Math.min(480 / img.width, 1);
    canvas.width = Math.round(img.width * scale);
    canvas.height = Math.round(img.height * scale);
    canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  }

  function showResult(jobId) {
    drawToCanvas(compareOriginal, state.origImage);
    fetch("/api/jobs/" + encodeURIComponent(jobId) + "/result").then(function (res) {
      if (!res.ok) throw new Error("Result not available.");
      return res.blob();
    }).then(function (blob) {
      if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
      state.resultUrl = URL.createObjectURL(blob);
      downloadBtn.href = state.resultUrl;
      var img = new Image();
      img.onload = function () {
        drawToCanvas(compareEdited, img);
        compareSlider.value = 50;
        applyCompare();
        resultSection.classList.remove("hidden");
        $("adsResultBelow").classList.remove("hidden");
        resultSection.scrollIntoView({ behavior: "smooth", block: "center" });
        showMessage("Object removed. Download your result below.", false);
      };
      img.src = state.resultUrl;
    }).catch(function (err) {
      showMessage(err.message || "Failed to load result.", true);
    });
  }

  function applyCompare() {
    var v = parseInt(compareSlider.value, 10) || 0;
    compareEdited.style.clipPath = "inset(0 " + (100 - v) + "% 0 0)";
  }

  // Return to the canvas with the original image AND the painted selection
  // intact, so the user can adjust the mask and re-run removal.
  function backToEditor() {
    if (state.busy || !state.origFile) return;
    resultSection.classList.add("hidden");
    $("adsResultBelow").classList.add("hidden");
    canvasScroll.classList.remove("hidden");
    toolbar.classList.remove("hidden");
    renderMask();
    layoutCanvases();
    updateButtons();
    setStatus(state.strokes.length ? "Selection ready" : "Ready");
    canvasScroll.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function startAgain() {
    state.jobId = null;
    state.origFile = null;
    state.origImage = null;
    state.strokes = [];
    state.redoStrokes = [];
    state.zoom = 1;
    state.origWidth = state.origHeight = 0;
    if (state.resultUrl) { URL.revokeObjectURL(state.resultUrl); state.resultUrl = null; }
    downloadBtn.removeAttribute("href");
    fileInput.value = "";
    resultSection.classList.add("hidden");
    canvasScroll.classList.add("hidden");
    toolbar.classList.add("hidden");
    $("adsResultBelow").classList.add("hidden");
    uploadZone.classList.remove("hidden");
    jobMessage.classList.add("hidden");
    zoomLabel.textContent = "100%";
    canvasWrap.style.width = "";
    setBusy(false);
    setStatus("Ready");
  }

  /* ---------------- helpers ---------------- */
  function setBusy(busy) {
    state.busy = busy;
    btnRemove.disabled = busy || !state.strokes.length;
    btnUndo.disabled = busy || !state.strokes.length;
    btnRedo.disabled = busy || !state.redoStrokes.length;
    btnClear.disabled = busy || !state.strokes.length;
    btnZoomIn.disabled = busy;
    btnZoomOut.disabled = busy;
    btnZoomFit.disabled = busy;
    toolBrush.disabled = busy;
    toolEraser.disabled = busy;
    pickImageBtn.disabled = busy;
    canvasWrap.style.pointerEvents = busy ? "none" : "auto";
  }

  function showProcessing(show) {
    processingOverlay.classList.toggle("hidden", !show);
    processingOverlay.classList.toggle("flex", show);
  }

  function showMessage(text, isError) {
    jobMessage.textContent = text;
    jobMessage.classList.remove("hidden", "bg-red-700", "bg-blue-600");
    jobMessage.classList.add(isError ? "bg-red-700" : "bg-blue-600");
    if (!isError) setTimeout(function () { jobMessage.classList.add("hidden"); }, 5000);
  }

  init();
})();
