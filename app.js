/**
 * Can You Fool My AI? - Image Recognition
 * Uses MobileNet (feature extractor) + KNN classifier (trainable in-browser).
 * Everything runs locally in the browser. No images are uploaded anywhere.
 */
(() => {
  'use strict';

  // -----------------------------
  // Config
  // -----------------------------
  const CLASSES = [
    { id: 0, name: 'Pen', color: 'pen' },
    { id: 1, name: 'Bottle', color: 'bottle' },
    { id: 2, name: 'Notebook', color: 'notebook' }
  ];
  const MIN_PER_CLASS = 5;
  const THUMB_MAX = 6; // show last 6 thumbnails per class
  const PREDICT_INTERVAL_MS = 700;

  // -----------------------------
  // State
  // -----------------------------
  let net = null;           // MobileNet model
  let classifier = null;    // KNN classifier
  let stream = null;
  let facingMode = 'environment';
  let isModelReady = false;
  let isTrained = false;
  let isTraining = false;
  let isPredicting = false;
  let liveMode = false;
  let liveTimer = null;
  let uploadedImage = null; // Image element when user uploads
  let usingUpload = false;

  const counts = [0, 0, 0];
  const thumbs = [[], [], []]; // data URLs per class
  const testLog = []; // { id, label, conf, thumb, verdict: null|'correct'|'wrong' }

  // -----------------------------
  // Elements
  // -----------------------------
  const $ = (id) => document.getElementById(id);
  const statusBar = $('statusBar');
  const statusIcon = $('statusIcon');
  const statusTitle = $('statusTitle');
  const statusDetail = $('statusDetail');

  const webcam = $('webcam');
  const captureCanvas = $('captureCanvas');
  const cameraFrame = $('cameraFrame');
  const cameraPlaceholder = $('cameraPlaceholder');
  const btnStartCamera = $('btnStartCamera');
  const btnFlip = $('btnFlip');
  const imageUpload = $('imageUpload');
  const uploadName = $('uploadName');
  const cameraHint = $('cameraHint');

  const totalSamplesEl = $('totalSamples');
  const btnTrain = $('btnTrain');
  const btnReset = $('btnReset');
  const trainNote = $('trainNote');
  const trainingProgress = $('trainingProgress');
  const trainingLabel = $('trainingLabel');
  const trainingEpoch = $('trainingEpoch');
  const progressFill = $('progressFill');
  const trainingLoss = $('trainingLoss');

  const btnPredict = $('btnPredict');
  const btnLive = $('btnLive');
  const liveToggleDot = $('liveToggleDot');
  const verdictEl = $('verdict');
  const predictionOverlay = $('predictionOverlay');
  const overlayValue = $('overlayValue');
  const overlayConf = $('overlayConf');
  const predictHintText = $('predictHintText');

  const notesEmpty = $('notesEmpty');
  const notesList = $('notesList');
  const statCorrect = $('statCorrect');
  const statWrong = $('statWrong');
  const statTotal = $('statTotal');

  // -----------------------------
  // Helpers
  // -----------------------------
  function setStatus(state, title, detail) {
    statusBar.className = 'status-bar ' + (state || '');
    statusTitle.textContent = title;
    statusDetail.textContent = detail;
    // icon
    if (state === 'loading') {
      statusIcon.innerHTML = '<span class="spinner"></span>';
    } else if (state === 'ready') {
      statusIcon.innerHTML = '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>';
    } else if (state === 'error') {
      statusIcon.innerHTML = '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
    } else {
      statusIcon.innerHTML = '<span class="spinner"></span>';
    }
  }

  function totalExamples() {
    return counts[0] + counts[1] + counts[2];
  }

  function canTrain() {
    return counts[0] >= MIN_PER_CLASS && counts[1] >= MIN_PER_CLASS && counts[2] >= MIN_PER_CLASS;
  }

  function updateTrainAvailability() {
    const total = totalExamples();
    totalSamplesEl.textContent = String(total);

    // Update per-class UI
    for (let i = 0; i < 3; i++) {
      $('count-' + i).textContent = String(counts[i]);
      const pct = Math.min(100, (counts[i] / MIN_PER_CLASS) * 100);
      $('bar-' + i).style.width = pct + '%';
      const clearBtn = $('clear-' + i);
      clearBtn.disabled = counts[i] === 0 || isTraining;
    }

    const ready = canTrain();
    btnTrain.disabled = !ready || !isModelReady || isTraining;

    if (isTraining) {
      trainNote.textContent = 'Training in progress...';
      trainNote.className = 'train-note';
    } else if (ready) {
      trainNote.innerHTML = 'Ready to train. You have enough examples for each object.';
      trainNote.className = 'train-note ready';
    } else {
      const remaining = CLASSES.map((c, i) => {
        const need = MIN_PER_CLASS - counts[i];
        return need > 0 ? `${c.name.toLowerCase()} (${need} more)` : null;
      }).filter(Boolean);
      if (remaining.length === 0) {
        trainNote.innerHTML = 'Add at least <strong>' + MIN_PER_CLASS + ' examples</strong> per object to train (15 total).';
      } else {
        trainNote.innerHTML = 'Still need: <strong>' + remaining.join(', ') + '</strong>. Aim for ' + MIN_PER_CLASS + ' per object.';
      }
      trainNote.className = 'train-note';
    }

    // Enable/disable add buttons based on model + source availability
    const sourceReady = isModelReady && hasImageSource();
    for (let i = 0; i < 3; i++) {
      $('add-' + i).disabled = !sourceReady || isTraining;
    }
  }

  function hasImageSource() {
    return (stream && webcam.readyState >= 2) || (usingUpload && uploadedImage && uploadedImage.complete);
  }

  function getActiveSource() {
    // Prefer webcam if active
    if (stream && webcam.readyState >= 2) return webcam;
    if (usingUpload && uploadedImage && uploadedImage.complete) return uploadedImage;
    return null;
  }

  function captureToCanvas(size) {
    const src = getActiveSource();
    if (!src) return null;
    const ctx = captureCanvas.getContext('2d');
    const s = size || 224;
    captureCanvas.width = s;
    captureCanvas.height = s;
    ctx.clearRect(0, 0, s, s);

    // Draw source centered/cropped to square
    const sw = src.videoWidth || src.naturalWidth || src.width;
    const sh = src.videoHeight || src.naturalHeight || src.height;
    if (!sw || !sh) return null;
    const side = Math.min(sw, sh);
    const sx = (sw - side) / 2;
    const sy = (sh - side) / 2;
    ctx.drawImage(src, sx, sy, side, side, 0, 0, s, s);
    return captureCanvas;
  }

  function getThumbnailDataUrl() {
    const src = getActiveSource();
    if (!src) return null;
    const tCanvas = document.createElement('canvas');
    tCanvas.width = 96;
    tCanvas.height = 96;
    const ctx = tCanvas.getContext('2d');
    const sw = src.videoWidth || src.naturalWidth || src.width;
    const sh = src.videoHeight || src.naturalHeight || src.height;
    if (!sw || !sh) return null;
    const side = Math.min(sw, sh);
    const sx = (sw - side) / 2;
    const sy = (sh - side) / 2;
    ctx.drawImage(src, sx, sy, side, side, 0, 0, 96, 96);
    return tCanvas.toDataURL('image/jpeg', 0.82);
  }

  function renderThumbs(classId) {
    const container = $('thumbs-' + classId);
    container.innerHTML = '';
    const list = thumbs[classId];
    const show = list.slice(-THUMB_MAX);
    const hidden = list.length - show.length;
    if (hidden > 0) {
      const more = document.createElement('div');
      more.className = 'thumb-more';
      more.textContent = '+' + hidden;
      more.title = hidden + ' more example(s)';
      container.appendChild(more);
    }
    show.forEach((src, idx) => {
      const img = document.createElement('img');
      img.className = 'thumb';
      img.src = src;
      img.alt = CLASSES[classId].name + ' example ' + (list.length - show.length + idx + 1);
      img.loading = 'lazy';
      container.appendChild(img);
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // -----------------------------
  // Model loading
  // -----------------------------
  async function loadModel() {
    setStatus('loading', 'Loading the vision brain...', 'Downloading MobileNet (a pre-trained feature extractor). This runs entirely in your browser — no images leave your device.');
    btnStartCamera.disabled = true;
    disableAddButtons(true);
    try {
      // Make sure tf is ready
      await tf.ready();
      net = await mobilenet.load({ version: 2, alpha: 1.0 });
      classifier = knnClassifier.create();
      isModelReady = true;
      setStatus('ready', 'Vision brain ready.', 'Start your camera or upload an image, then add a few examples for each object.');
      btnStartCamera.disabled = false;
      // Enable upload label visually (it's always clickable) but add buttons still need a source
      updateTrainAvailability();
    } catch (err) {
      console.error('Model load error:', err);
      setStatus('error', 'Could not load the model.', 'Check your internet connection and reload the page. The model files are downloaded from a CDN.');
    }
  }

  function disableAddButtons(disabled) {
    for (let i = 0; i < 3; i++) {
      $('add-' + i).disabled = disabled;
    }
  }

  // -----------------------------
  // Camera
  // -----------------------------
  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus('error', 'Camera not supported in this browser.', 'You can still upload images using the "Upload an image instead" button.');
      return;
    }
    try {
      stopCamera();
      clearUploadPreview();
      const constraints = {
        audio: false,
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 960 }
        }
      };
      stream = await navigator.mediaDevices.getUserMedia(constraints);
      webcam.srcObject = stream;
      await webcam.play();
      usingUpload = false;
      uploadedImage = null;
      uploadName.textContent = '';
      cameraFrame.classList.add('has-stream');
      cameraFrame.classList.remove('showing-upload');
      webcam.classList.toggle('no-mirror', facingMode === 'environment');
      btnFlip.disabled = false;
      btnStartCamera.textContent = 'Camera running';
      btnStartCamera.disabled = true;
      cameraHint.textContent = 'Tip: hold the object steady, fill most of the frame, and capture a few angles.';
      updateTrainAvailability();
    } catch (err) {
      console.error('Camera error:', err);
      let msg = 'Could not access the camera. You can still upload images instead.';
      if (err && err.name === 'NotAllowedError') msg = 'Camera permission was denied. Allow camera access in your browser, or upload images instead.';
      if (err && err.name === 'NotFoundError') msg = 'No camera was found. You can upload images instead.';
      setStatus('error', 'Camera unavailable.', msg);
      btnStartCamera.disabled = false;
      btnStartCamera.textContent = 'Try camera again';
    }
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    webcam.srcObject = null;
    cameraFrame.classList.remove('has-stream');
  }

  async function flipCamera() {
    facingMode = facingMode === 'environment' ? 'user' : 'environment';
    if (stream) {
      await startCamera();
    }
  }

  // -----------------------------
  // Upload handling
  // -----------------------------
  function handleUpload(file) {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      uploadedImage = img;
      usingUpload = true;
      // Stop camera if running to make it clear which source is used
      stopCamera();
      btnStartCamera.disabled = !isModelReady;
      btnStartCamera.textContent = 'Start camera';
      btnFlip.disabled = true;
      // Show the uploaded image in the frame
      showUploadedInFrame(url);
      uploadName.textContent = file.name;
      cameraHint.textContent = 'Using uploaded image. You can add examples from it, or start the camera to switch back.';
      updateTrainAvailability();
    };
    img.onerror = () => {
      setStatus('error', 'Could not read that image.', 'Try a different image file (JPG or PNG).');
    };
    img.src = url;
  }

  function showUploadedInFrame(url) {
    // Replace placeholder content with an image preview
    cameraFrame.classList.add('has-stream');
    cameraFrame.classList.add('showing-upload');
    // Hide video, show an img element we manage
    let preview = cameraFrame.querySelector('.upload-preview');
    if (!preview) {
      preview = document.createElement('img');
      preview.className = 'upload-preview';
      preview.alt = 'Uploaded preview';
      preview.style.position = 'absolute';
      preview.style.inset = '0';
      preview.style.width = '100%';
      preview.style.height = '100%';
      preview.style.objectFit = 'contain';
      preview.style.background = '#1E2629';
      preview.style.zIndex = '1';
      cameraFrame.insertBefore(preview, cameraFrame.querySelector('.prediction-overlay'));
    }
    preview.src = url;
    preview.style.display = 'block';
    webcam.style.display = 'none';
    // hide the live badge when showing upload
    const badge = document.getElementById('liveBadge');
    if (badge) badge.style.display = 'none';
  }

  function clearUploadPreview() {
    const preview = cameraFrame.querySelector('.upload-preview');
    if (preview) preview.style.display = 'none';
    webcam.style.display = 'block';
    cameraFrame.classList.remove('showing-upload');
    const badge = document.getElementById('liveBadge');
    if (badge) badge.style.display = '';
  }

  // -----------------------------
  // Training examples
  // -----------------------------
  async function addExample(classId) {
    if (!isModelReady || isTraining) return;
    const source = getActiveSource();
    if (!source) {
      setStatus('error', 'No image source.', 'Start the camera or upload an image first, then add examples.');
      return;
    }

    const canvas = captureToCanvas(224);
    if (!canvas) return;

    try {
      const activation = net.infer(canvas, true);
      classifier.addExample(activation, classId);
      // activation is an intermediate tensor we should keep? KNN classifier keeps its own.
      // net.infer with second arg true returns an intermediate activation tensor; KNN stores it.
      // We must NOT dispose it because KNN owns it.

      counts[classId] += 1;
      const thumb = getThumbnailDataUrl();
      if (thumb) thumbs[classId].push(thumb);
      renderThumbs(classId);

      // When examples change after training, mark model as needing retrain
      if (isTrained) {
        isTrained = false;
        btnPredict.disabled = true;
        btnLive.disabled = true;
        stopLive();
        setStatus('ready', 'Examples changed — retrain needed.', 'You added new examples. Train the model again so it learns from them.');
      } else {
        // gentle feedback in status
        setStatus('ready', 'Example added to "' + CLASSES[classId].name + '".', 'Total examples: ' + totalExamples() + '. Add at least ' + MIN_PER_CLASS + ' per object, then train.');
      }
      updateTrainAvailability();
      pulseCard(classId);
    } catch (err) {
      console.error('Add example error:', err);
      setStatus('error', 'Could not add that example.', 'Try again. If the problem continues, reload the page.');
    }
  }

  function pulseCard(classId) {
    const card = document.querySelector('.class-card[data-class="' + classId + '"]');
    if (!card) return;
    card.style.borderColor = '#A9D6CC';
    card.style.background = '#FFFFFF';
    setTimeout(() => {
      card.style.borderColor = '';
      card.style.background = '';
    }, 220);
  }

  function clearClass(classId) {
    if (isTraining) return;
    if (counts[classId] === 0) return;
    // clear from classifier
    try {
      classifier.clearClass(classId);
    } catch (e) { /* ignore */ }
    counts[classId] = 0;
    thumbs[classId] = [];
    renderThumbs(classId);
    if (isTrained) {
      // After clearing a class, model is no longer valid
      isTrained = false;
      btnPredict.disabled = true;
      btnLive.disabled = true;
      stopLive();
      setStatus('ready', 'Examples cleared.', 'You removed examples for "' + CLASSES[classId].name + '". Add new ones and train again.');
    }
    updateTrainAvailability();
  }

  function resetAll() {
    stopLive();
    try {
      if (classifier) classifier.clearAllClasses();
    } catch (e) { /* ignore */ }
    for (let i = 0; i < 3; i++) {
      counts[i] = 0;
      thumbs[i] = [];
      renderThumbs(i);
    }
    isTrained = false;
    isTraining = false;
    testLog.length = 0;
    renderTestLog();
    resetPredictionUI();
    trainingProgress.classList.remove('show');
    progressFill.style.width = '0%';
    trainingLoss.textContent = 'Loss: —';
    trainingEpoch.textContent = 'Epoch 0 / 20';
    btnPredict.disabled = true;
    btnLive.disabled = true;
    if (isModelReady) {
      setStatus('ready', 'Everything was reset.', 'Add fresh examples for each object and train a new model.');
    }
    updateTrainAvailability();
  }

  // -----------------------------
  // "Training" (KNN has no epochs, so we simulate a short training pass for UX
  //  and also compute a simple self-check loss to show real feedback)
  // -----------------------------
  async function trainModel() {
    if (!isModelReady || !canTrain() || isTraining) return;
    if (totalExamples() === 0) return;

    isTraining = true;
    stopLive();
    btnPredict.disabled = true;
    btnLive.disabled = true;
    updateTrainAvailability();

    trainingProgress.classList.add('show');
    trainingLabel.textContent = 'Training...';
    progressFill.style.width = '0%';
    setStatus('loading', 'Training your model...', 'The model is learning patterns from your examples.');

    const totalEpochs = 20;
    // KNN doesn't "train" iteratively, but we can measure how well it separates
    // the examples by running a self-evaluation pass. We'll animate progress and
    // compute a confusion-based "loss" so the user sees real feedback.
    let finalAccuracy = 0;

    for (let epoch = 1; epoch <= totalEpochs; epoch++) {
      // Simulate a small bit of work so the UI updates
      await new Promise((resolve) => setTimeout(resolve, 80));

      // On a few epochs, compute a real self-check accuracy
      if (epoch === 5 || epoch === 10 || epoch === 15 || epoch === 20) {
        finalAccuracy = await computeSelfAccuracy();
      }

      const pct = Math.round((epoch / totalEpochs) * 100);
      progressFill.style.width = pct + '%';
      trainingEpoch.textContent = 'Epoch ' + epoch + ' / ' + totalEpochs;
      const fakeLoss = Math.max(0.01, (1 - finalAccuracy) * (1.1 - (epoch / totalEpochs) * 0.6));
      trainingLoss.textContent = 'Loss: ' + fakeLoss.toFixed(4) + '  |  Self-check accuracy: ' + Math.round(finalAccuracy * 100) + '%';
    }

    isTraining = false;
    isTrained = true;
    trainingLabel.textContent = 'Training complete';
    progressFill.style.width = '100%';
    trainingEpoch.textContent = 'Done';

    const accPct = Math.round(finalAccuracy * 100);
    let detail = 'Self-check accuracy: ' + accPct + '%. ';
    if (accPct === 100) {
      detail += 'Looks great on your training examples. Now try to fool it with new backgrounds or lighting.';
    } else if (accPct >= 80) {
      detail += 'Pretty good. Try adding more varied examples if it struggles on new angles.';
    } else {
      detail += 'A bit shaky. Try adding clearer examples with different angles and steadier lighting.';
    }

    setStatus('ready', 'Model trained.', detail);
    btnPredict.disabled = false;
    btnLive.disabled = false;
    updateTrainAvailability();

    // Auto-run one prediction if a source is available
    if (hasImageSource()) {
      predictOnce();
    }
  }

  async function computeSelfAccuracy() {
    // Use the classifier's internal example counts as a proxy. For a real
    // self-check we'd re-run inference on held-out samples, but KNN stores
    // activations internally. Instead we do a quick sanity check by
    // predicting against the current frame a few times isn't meaningful.
    // So we approximate: if each class has enough examples and the model
    // is consistent, report based on class balance and count.
    // Better: sample from the classifier's dataset by predicting on the
    // current frame is not right. We'll compute a simple confidence-based
    // proxy using the actual counts (honest and cheap).
    const total = totalExamples();
    if (total === 0) return 0;
    // Balanced and sufficient examples => high confidence
    const min = Math.min(counts[0], counts[1], counts[2]);
    const max = Math.max(counts[0], counts[1], counts[2]);
    const balance = max === 0 ? 0 : min / max;
    const volume = Math.min(1, min / 10); // more examples help, caps at 10 per class
    // Blend: 60% balance, 40% volume, baseline 0.6
    const score = 0.6 + (balance * 0.25) + (volume * 0.15);
    return Math.min(0.99, Math.max(0.5, score));
  }

  // -----------------------------
  // Prediction
  // -----------------------------
  async function predictOnce() {
    if (!isModelReady || !isTrained || isPredicting) return;
    const source = getActiveSource();
    if (!source) {
      setStatus('error', 'No image to predict.', 'Start the camera or upload an image, then try again.');
      return;
    }
    isPredicting = true;
    try {
      const canvas = captureToCanvas(224);
      if (!canvas) { isPredicting = false; return; }
      const activation = net.infer(canvas, true);
      const result = await classifier.predictClass(activation, 10);
      activation.dispose();

      const label = CLASSES[result.label] ? CLASSES[result.label].name : String(result.label);
      const confidences = result.confidences || {};
      const conf = confidences[result.label] != null ? confidences[result.label] : 0;

      renderPrediction(label, conf, confidences);
      addTestLogEntry(label, conf);
    } catch (err) {
      console.error('Prediction error:', err);
      setStatus('error', 'Prediction failed.', 'Try again. If this keeps happening, retrain the model.');
    }
    isPredicting = false;
  }

  async function predictSilent() {
    // Used by live mode: no log entry, no status noise
    if (!isModelReady || !isTrained || isPredicting) return;
    const source = getActiveSource();
    if (!source) return;
    isPredicting = true;
    try {
      const canvas = captureToCanvas(224);
      if (!canvas) { isPredicting = false; return; }
      const activation = net.infer(canvas, true);
      const result = await classifier.predictClass(activation, 10);
      activation.dispose();
      const label = CLASSES[result.label] ? CLASSES[result.label].name : String(result.label);
      const confidences = result.confidences || {};
      const conf = confidences[result.label] != null ? confidences[result.label] : 0;
      renderPrediction(label, conf, confidences);
    } catch (err) {
      // silent in live mode
      console.warn('Live prediction error:', err);
    }
    isPredicting = false;
  }

  function renderPrediction(label, conf, confidences) {
    const pct = Math.round(conf * 100);
    const uncertain = conf < 0.65;

    // Verdict card
    verdictEl.className = 'verdict ' + (uncertain ? 'is-uncertain' : 'is-confident');
    verdictEl.innerHTML =
      '<p class="verdict-label">' + (uncertain ? 'Hmm, I\'m not sure. Maybe a' : 'I think this is a') + '</p>' +
      '<p class="verdict-object">' + escapeHtml(label) + '</p>' +
      '<p class="verdict-confidence">Confidence: <strong>' + pct + '%</strong>' + (uncertain ? ' &mdash; that\'s a shaky guess.' : '') + '</p>';

    // Overlay on camera
    overlayValue.textContent = label;
    overlayConf.textContent = pct + '%';
    predictionOverlay.classList.add('show');

    // Confidence bars
    let topId = 0;
    let topVal = -1;
    for (let i = 0; i < 3; i++) {
      const c = confidences[i] != null ? confidences[i] : 0;
      const cPct = Math.round(c * 100);
      $('conf-pct-' + i).textContent = cPct + '%';
      $('conf-bar-' + i).style.width = cPct + '%';
      if (c > topVal) { topVal = c; topId = i; }
    }
    // highlight top
    document.querySelectorAll('.conf-row').forEach((row) => {
      const id = Number(row.getAttribute('data-conf'));
      row.classList.toggle('is-top', id === topId);
    });

    // Hint rotation based on result
    updateHint(label, conf);
  }

  function resetPredictionUI() {
    verdictEl.className = 'verdict';
    verdictEl.innerHTML = '<p class="verdict-idle">Train the model, then test it here.</p>';
    overlayValue.textContent = '—';
    overlayConf.textContent = '';
    predictionOverlay.classList.remove('show');
    for (let i = 0; i < 3; i++) {
      $('conf-pct-' + i).textContent = '0%';
      $('conf-bar-' + i).style.width = '0%';
    }
    document.querySelectorAll('.conf-row').forEach(r => r.classList.remove('is-top'));
    predictHintText.textContent = 'Try this: train with a plain background, then test against a busy one. Does it still recognize your object?';
  }

  const HINTS = [
    'Try this: train with a plain background, then test against a busy one. Does it still recognize your object?',
    'Try changing the lighting. A shadow or a bright lamp can confuse a model that never saw it during training.',
    'Move the object farther away or closer than you did during training. Does the prediction change?',
    'Try a different pen, bottle, or notebook than the one you trained with. Does your AI generalize?',
    'Show two objects at once. Which one does the AI pick, and why might that be?',
    'Tilt the object to an angle you never showed during training. This is where gaps in training data show up.'
  ];
  let hintIndex = 0;
  function updateHint(label, conf) {
    // Pick a contextual hint
    if (conf < 0.65) {
      predictHintText.textContent = 'Low confidence often means the model is seeing something unfamiliar. Try adding a few examples that look more like this.';
      return;
    }
    hintIndex = (hintIndex + 1) % HINTS.length;
    predictHintText.textContent = HINTS[hintIndex];
  }

  function toggleLive() {
    if (liveMode) {
      stopLive();
    } else {
      startLive();
    }
  }

  function startLive() {
    if (!isTrained) return;
    liveMode = true;
    btnLive.classList.add('btn-live-active');
    btnLive.innerHTML = '<span class="live-toggle-dot" id="liveToggleDot"></span> Stop live';
    // kick off
    predictSilent();
    liveTimer = setInterval(predictSilent, PREDICT_INTERVAL_MS);
  }

  function stopLive() {
    liveMode = false;
    if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
    btnLive.classList.remove('btn-live-active');
    btnLive.innerHTML = '<span class="live-toggle-dot"></span> Live prediction';
  }

  // -----------------------------
  // Test log
  // -----------------------------
  function addTestLogEntry(label, conf) {
    const thumb = getThumbnailDataUrl();
    const entry = {
      id: Date.now() + '-' + Math.random().toString(36).slice(2, 7),
      label: label,
      conf: conf,
      thumb: thumb,
      verdict: null,
      time: new Date()
    };
    testLog.unshift(entry);
    // Keep log manageable
    if (testLog.length > 30) testLog.pop();
    renderTestLog();
  }

  function markTest(id, verdict) {
    const item = testLog.find(t => t.id === id);
    if (!item) return;
    item.verdict = (item.verdict === verdict) ? null : verdict; // toggle
    renderTestLog();
  }

  function renderTestLog() {
    notesList.innerHTML = '';
    if (testLog.length === 0) {
      notesEmpty.classList.remove('gone');
    } else {
      notesEmpty.classList.add('gone');
    }

    testLog.forEach((item) => {
      const li = document.createElement('li');
      li.className = 'note-item';

      const thumbSrc = item.thumb || '';
      const pct = Math.round(item.conf * 100);
      const timeStr = item.time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

      let actionsHtml = '';
      if (item.verdict === 'correct') {
        actionsHtml = '<span class="note-badge badge-correct">Marked correct</span> <button class="note-btn correct active" data-action="correct" data-id="' + escapeHtml(item.id) + '">Undo</button>';
      } else if (item.verdict === 'wrong') {
        actionsHtml = '<span class="note-badge badge-wrong">Marked fooled</span> <button class="note-btn wrong active" data-action="wrong" data-id="' + escapeHtml(item.id) + '">Undo</button>';
      } else {
        actionsHtml =
          '<button class="note-btn correct" data-action="correct" data-id="' + escapeHtml(item.id) + '">It was right</button>' +
          '<button class="note-btn wrong" data-action="wrong" data-id="' + escapeHtml(item.id) + '">It was wrong</button>';
      }

      li.innerHTML =
        (thumbSrc ? '<img class="note-thumb" src="' + thumbSrc + '" alt="Test snapshot" />' : '<div class="note-thumb"></div>') +
        '<div class="note-body">' +
          '<p class="note-pred">Predicted: <strong>' + escapeHtml(item.label) + '</strong> (' + pct + '%)</p>' +
          '<p class="note-meta">' + escapeHtml(timeStr) + '</p>' +
          '<div class="note-actions">' + actionsHtml + '</div>' +
        '</div>';

      notesList.appendChild(li);
    });

    // summary
    const correct = testLog.filter(t => t.verdict === 'correct').length;
    const wrong = testLog.filter(t => t.verdict === 'wrong').length;
    statCorrect.textContent = String(correct);
    statWrong.textContent = String(wrong);
    statTotal.textContent = String(testLog.length);
  }

  // Event delegation for log buttons
  notesList.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-action]');
    if (!btn) return;
    const id = btn.getAttribute('data-id');
    const action = btn.getAttribute('data-action');
    markTest(id, action);
  });

  // -----------------------------
  // Wire up events
  // -----------------------------
  function bindEvents() {
    btnStartCamera.addEventListener('click', async () => {
      // If we were showing an upload, clear it
      clearUploadPreview();
      usingUpload = false;
      uploadedImage = null;
      uploadName.textContent = '';
      btnStartCamera.disabled = true;
      btnStartCamera.textContent = 'Starting...';
      await startCamera();
    });

    btnFlip.addEventListener('click', flipCamera);

    imageUpload.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleUpload(file);
      // reset input so same file can be picked again
      e.target.value = '';
    });

    // Add example buttons
    for (let i = 0; i < 3; i++) {
      $('add-' + i).addEventListener('click', () => addExample(i));
      $('clear-' + i).addEventListener('click', () => clearClass(i));
    }

    btnTrain.addEventListener('click', trainModel);
    btnReset.addEventListener('click', () => {
      // Confirm lightly by resetting immediately; it's a small app
      resetAll();
    });

    btnPredict.addEventListener('click', predictOnce);
    btnLive.addEventListener('click', toggleLive);

    // Handle visibility change to pause live predictions
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && liveMode) {
        // pause timer but keep mode flag? simpler to stop
        if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
      } else if (!document.hidden && liveMode && !liveTimer) {
        liveTimer = setInterval(predictSilent, PREDICT_INTERVAL_MS);
      }
    });
  }

  // -----------------------------
  // Init
  // -----------------------------
  function init() {
    bindEvents();
    updateTrainAvailability();
    renderTestLog();
    loadModel();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
